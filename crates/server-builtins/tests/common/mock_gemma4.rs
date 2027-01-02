//! Unified configurable mock [`Gemma4Executor`] and Prometheus in-flight helper for
//! `tensa-server-builtins` integration tests.
#![allow(dead_code, clippy::expect_used, clippy::unwrap_used)]

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use serde_json::json;
use tensa_gemma4::{ChatMessage, GenerationResult, StreamDelta, ToolCallRecord, ToolDefinition};
use tensa_server_builtins::gemma4::{
    BoxFuture, Gemma4ApiError, Gemma4ChatInput, Gemma4CompletionInput, Gemma4Executor,
    Gemma4Metrics, Gemma4StreamEvent,
};
use tokio::sync::{Notify, Semaphore, mpsc};

use super::http::wait_gauge_zero;

#[derive(Debug, Clone)]
pub enum Gemma4ReplyMode {
    NumberedChunks {
        chunks: usize,
        per_chunk_delay_ms: u64,
    },
    RichStreaming {
        emit_tool_call: bool,
    },
    StaticText {
        chat_text: &'static str,
        comp_text: &'static str,
    },
}

fn gen_result(
    text: String,
    thinking: String,
    tool_calls: Vec<ToolCallRecord>,
    prompt_tokens: usize,
    cached_prefix_tokens: usize,
    generated_tokens: usize,
    finish_reason: &str,
) -> GenerationResult {
    GenerationResult {
        text,
        thinking,
        tool_calls,
        prompt_tokens,
        cached_prefix_tokens,
        generated_tokens,
        ttft_secs: 0.001,
        decode_secs: 0.002,
        finish_reason: finish_reason.to_owned(),
        matched_stop: None,
    }
}

#[derive(Debug)]
pub struct MockGemma4Executor {
    pub default_model: String,
    pub extra_models: Vec<String>,
    pub mode: Gemma4ReplyMode,
    pub fail: Arc<AtomicBool>,
    pub concurrency: Arc<Semaphore>,
    pub queued: Arc<AtomicUsize>,
    pub max_queued: usize,
    pub gate: Arc<Notify>,
    pub use_gate: Arc<AtomicBool>,
    pub started: Arc<AtomicUsize>,
    pub cancelled: Arc<AtomicUsize>,
    pub completed: Arc<AtomicUsize>,
    pub metrics: Option<Arc<Gemma4Metrics>>,
    pub recorded_tools: Mutex<Vec<usize>>,
    pub seen_images: Arc<Mutex<Vec<String>>>,
}

impl MockGemma4Executor {
    pub fn chaos(model_id: &str) -> Self {
        Self {
            default_model: model_id.to_owned(),
            extra_models: Vec::new(),
            mode: Gemma4ReplyMode::NumberedChunks {
                chunks: 4,
                per_chunk_delay_ms: 0,
            },
            fail: Arc::new(AtomicBool::new(false)),
            concurrency: Arc::new(Semaphore::new(64)),
            queued: Arc::new(AtomicUsize::new(0)),
            max_queued: 16,
            gate: Arc::new(Notify::new()),
            use_gate: Arc::new(AtomicBool::new(false)),
            started: Arc::new(AtomicUsize::new(0)),
            cancelled: Arc::new(AtomicUsize::new(0)),
            completed: Arc::new(AtomicUsize::new(0)),
            metrics: None,
            recorded_tools: Mutex::new(Vec::new()),
            seen_images: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn chaos_paced(model_id: &str, chunks: usize, per_chunk_delay_ms: u64) -> Self {
        Self {
            mode: Gemma4ReplyMode::NumberedChunks {
                chunks,
                per_chunk_delay_ms,
            },
            ..Self::chaos(model_id)
        }
    }

    pub fn chaos_single_slot_queue(model_id: &str, max_queued: usize) -> Self {
        Self {
            concurrency: Arc::new(Semaphore::new(1)),
            max_queued,
            use_gate: Arc::new(AtomicBool::new(true)),
            ..Self::chaos(model_id)
        }
    }

    pub fn rich(metrics: Arc<Gemma4Metrics>, emit_tool_call: bool) -> Self {
        Self {
            extra_models: vec!["gemma4-e4b".to_owned()],
            mode: Gemma4ReplyMode::RichStreaming { emit_tool_call },
            metrics: Some(metrics),
            ..Self::chaos("gemma4")
        }
    }

    pub fn static_ok(model_id: &str) -> Self {
        Self {
            mode: Gemma4ReplyMode::StaticText {
                chat_text: "gemma-ok",
                comp_text: "ok",
            },
            ..Self::chaos(model_id)
        }
    }
}

impl Gemma4Executor for MockGemma4Executor {
    fn default_model_id(&self) -> &str {
        &self.default_model
    }

    fn matches_model(&self, model_id: &str) -> bool {
        model_id == self.default_model || self.extra_models.iter().any(|m| m == model_id)
    }

    fn count_chat_tokens(
        &self,
        _model_id: String,
        _keep_alive: Option<Duration>,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        _enable_thinking: bool,
    ) -> BoxFuture<'_, Result<usize, Gemma4ApiError>> {
        let mode = self.mode.clone();
        Box::pin(async move {
            if self.fail.load(Ordering::SeqCst) {
                return Err(Gemma4ApiError::internal("gemma4 chaos failure"));
            }
            Ok(match mode {
                Gemma4ReplyMode::RichStreaming { .. } => messages.len() * 10 + tools.len() * 15 + 3,
                Gemma4ReplyMode::NumberedChunks { .. } => messages.len().saturating_mul(8).max(4),
                Gemma4ReplyMode::StaticText { .. } => messages.len().max(1) * 4,
            })
        })
    }

    fn start_chat_stream(
        &self,
        input: Gemma4ChatInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        if let Ok(mut g) = self.recorded_tools.lock() {
            g.push(input.tools.len());
        }
        let (mode, metrics, seen) = (
            self.mode.clone(),
            self.metrics.clone(),
            Arc::clone(&self.seen_images),
        );
        Box::pin(async move {
            if self.fail.load(Ordering::SeqCst) {
                return Err(Gemma4ApiError::internal("gemma4 chaos failure"));
            }
            if let Ok(mut g) = seen.lock() {
                g.extend(input.messages.iter().map(|m| format!("{:?}", m.content)));
            }
            match mode {
                Gemma4ReplyMode::NumberedChunks {
                    chunks,
                    per_chunk_delay_ms,
                } => {
                    let prev = self.queued.fetch_add(1, Ordering::AcqRel);
                    if prev > self.max_queued {
                        self.queued.fetch_sub(1, Ordering::AcqRel);
                        return Err(Gemma4ApiError::overloaded("gemma4 queue full"));
                    }
                    let permit = Arc::clone(&self.concurrency)
                        .acquire_owned()
                        .await
                        .map_err(|_| Gemma4ApiError::internal("semaphore closed"))?;
                    let (queued, started, cancelled, completed) = (
                        Arc::clone(&self.queued),
                        Arc::clone(&self.started),
                        Arc::clone(&self.cancelled),
                        Arc::clone(&self.completed),
                    );
                    let (use_gate, gate, cancel) = (
                        self.use_gate.load(Ordering::SeqCst),
                        Arc::clone(&self.gate),
                        input.cancel,
                    );
                    let (tx, rx) = mpsc::channel(32);
                    tokio::spawn(async move {
                        let _permit = permit;
                        started.fetch_add(1, Ordering::SeqCst);
                        if use_gate {
                            gate.notified().await;
                        }
                        let mut text = String::new();
                        for i in 0..chunks {
                            let piece = format!("gemma-{i} ");
                            text.push_str(&piece);
                            if cancel.load(Ordering::Relaxed)
                                || tx
                                    .send(Gemma4StreamEvent::Delta(StreamDelta::Text(piece)))
                                    .await
                                    .is_err()
                            {
                                cancelled.fetch_add(1, Ordering::SeqCst);
                                queued.fetch_sub(1, Ordering::AcqRel);
                                return;
                            }
                            if per_chunk_delay_ms > 0 {
                                tokio::time::sleep(Duration::from_millis(per_chunk_delay_ms)).await;
                            }
                        }
                        completed.fetch_add(1, Ordering::SeqCst);
                        let res = gen_result(text, String::new(), Vec::new(), 6, 0, chunks, "stop");
                        let _ = tx.send(Gemma4StreamEvent::Finished(res)).await;
                        queued.fetch_sub(1, Ordering::AcqRel);
                    });
                    Ok(rx)
                }
                Gemma4ReplyMode::RichStreaming { emit_tool_call } => {
                    let (tx, rx) = mpsc::channel(32);
                    let thinking = if input.enable_thinking {
                        let _ = tx
                            .send(Gemma4StreamEvent::Delta(StreamDelta::Thinking(
                                "plan step".to_owned(),
                            )))
                            .await;
                        "plan step".to_owned()
                    } else {
                        String::new()
                    };
                    let (text, tool_calls, finish) = if emit_tool_call {
                        let args = json!({ "city": "Osaka" });
                        let _ = tx
                            .send(Gemma4StreamEvent::Delta(StreamDelta::ToolCall {
                                name: "get_weather".to_owned(),
                                arguments: args.clone(),
                            }))
                            .await;
                        (
                            String::new(),
                            vec![ToolCallRecord {
                                name: "get_weather".to_owned(),
                                arguments: args,
                            }],
                            "tool_calls",
                        )
                    } else {
                        for chunk in ["Hi ", "there"] {
                            let _ = tx
                                .send(Gemma4StreamEvent::Delta(StreamDelta::Text(
                                    chunk.to_owned(),
                                )))
                                .await;
                        }
                        ("Hi there".to_owned(), Vec::new(), "stop")
                    };
                    let res = gen_result(text, thinking, tool_calls, 24, 8, 6, finish);
                    if let Some(m) = metrics {
                        m.record_generation(&res);
                    }
                    let _ = tx.send(Gemma4StreamEvent::Finished(res)).await;
                    Ok(rx)
                }
                Gemma4ReplyMode::StaticText { chat_text, .. } => {
                    let (tx, rx) = mpsc::channel(8);
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Gemma4StreamEvent::Delta(StreamDelta::Text(
                                chat_text.to_owned(),
                            )))
                            .await;
                        let res = gen_result(
                            chat_text.to_owned(),
                            String::new(),
                            Vec::new(),
                            4,
                            0,
                            1,
                            "stop",
                        );
                        let _ = tx.send(Gemma4StreamEvent::Finished(res)).await;
                    });
                    Ok(rx)
                }
            }
        })
    }

    fn start_completion_stream(
        &self,
        input: Gemma4CompletionInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        let (mode, metrics) = (self.mode.clone(), self.metrics.clone());
        Box::pin(async move {
            if self.fail.load(Ordering::SeqCst) {
                return Err(Gemma4ApiError::internal("gemma4 chaos failure"));
            }
            let text = match mode {
                Gemma4ReplyMode::NumberedChunks { .. } => "gemma-comp ",
                Gemma4ReplyMode::RichStreaming { .. } => "completed",
                Gemma4ReplyMode::StaticText { comp_text, .. } => comp_text,
            };
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                if !input.cancel.load(Ordering::Relaxed) {
                    let _ = tx
                        .send(Gemma4StreamEvent::Delta(StreamDelta::Text(text.to_owned())))
                        .await;
                    let res =
                        gen_result(text.to_owned(), String::new(), Vec::new(), 4, 0, 1, "stop");
                    if let Some(m) = metrics {
                        m.record_generation(&res);
                    }
                    let _ = tx.send(Gemma4StreamEvent::Finished(res)).await;
                }
            });
            Ok(rx)
        })
    }
}

pub async fn wait_gemma_in_flight_zero(metrics: &Gemma4Metrics) {
    wait_gauge_zero(|| metrics.render_prometheus(), "gemma4_in_flight_requests").await;
}
