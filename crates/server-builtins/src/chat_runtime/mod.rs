//! Shared chat serving protocol & runtime primitives for built-in chat model families
//! (`nemotron`, `gemma4`, `inkling2`, `qwen4`, `causal_lm`, and future chat engines).
#![forbid(unsafe_code)]

pub mod anthropic;
pub mod dispatch;
pub mod messages;
pub mod openai;
pub mod prefix;
pub mod service;
#[cfg(feature = "blueprint")]
pub mod token_lm;

use std::{
    collections::VecDeque,
    convert::Infallible,
    fmt,
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    task::{Context, Poll},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use serde_json::{Value, json};
use tensa_runtime::RuntimeError;
use tensa_server::{
    ShutdownSignal,
    chat_metrics::{ChatCounters, Sample, Samples},
};
use tokio::sync::{mpsc, watch};

/// Boxed `Send` future returned by object-safe chat executor traits.
pub type ChatBoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Current Unix timestamp in whole seconds (saturating to `0` before the epoch).
#[must_use]
pub fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Generates a unique wire identifier formatted as `"{prefix}{sep}{32-hex-chars}"`.
#[must_use]
pub fn new_wire_id(prefix: &str, sep: char) -> String {
    #[cfg(any(
        feature = "gemma4",
        feature = "nemotron",
        feature = "mla",
        feature = "train",
        feature = "inkling2",
        feature = "qwen4"
    ))]
    {
        format!("{prefix}{sep}{}", uuid::Uuid::new_v4().simple())
    }
    #[cfg(not(any(
        feature = "gemma4",
        feature = "nemotron",
        feature = "mla",
        feature = "train",
        feature = "inkling2",
        feature = "qwen4"
    )))]
    {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let hi = splitmix64(nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let lo = splitmix64(hi ^ seq.wrapping_add(0xBF58_476D_1CE4_E5B9));
        format!("{prefix}{sep}{hi:016x}{lo:016x}")
    }
}

/// Parses the optional `X-Tensa-Keep-Alive` header using the host's canonical duration syntax.
#[must_use]
pub fn keep_alive_from_headers(headers: &HeaderMap) -> Option<Duration> {
    tensa_server::routes::parse_keep_alive_header(headers)
}

#[inline]
const fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Structured HTTP API error matching both OpenAI and Anthropic JSON error envelopes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatApiError {
    /// HTTP status code.
    pub status: StatusCode,
    /// Machine-readable error category.
    pub kind: &'static str,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional `Retry-After` delay in seconds.
    pub retry_after_secs: Option<u64>,
}

impl ChatApiError {
    fn new(
        status: StatusCode,
        kind: &'static str,
        msg: impl Into<String>,
        retry: Option<u64>,
    ) -> Self {
        Self {
            status,
            kind,
            message: msg.into(),
            retry_after_secs: retry,
        }
    }

    /// `400 Bad Request`.
    #[must_use]
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", msg, None)
    }

    /// `401 Unauthorized`.
    #[must_use]
    pub fn unauthorized(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::UNAUTHORIZED, "authentication_error", msg, None)
    }

    /// `403 Forbidden`.
    #[must_use]
    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, "permission_error", msg, None)
    }

    /// `404 Not Found`.
    #[must_use]
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found_error", msg, None)
    }

    /// `422 Unprocessable Entity`.
    #[must_use]
    pub fn unprocessable_entity(msg: impl Into<String>) -> Self {
        Self::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "length_limit_exceeded",
            msg,
            None,
        )
    }

    /// `429 Too Many Requests` with `Retry-After: 1`.
    #[must_use]
    pub fn overloaded(msg: impl Into<String>) -> Self {
        Self::new(
            StatusCode::TOO_MANY_REQUESTS,
            "overloaded_error",
            msg,
            Some(1),
        )
    }

    /// `429 Too Many Requests` / rate limit exceeded with `Retry-After >= 1`.
    #[must_use]
    pub fn rate_limited(msg: impl Into<String>, retry_after_secs: u64) -> Self {
        Self::new(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            msg,
            Some(retry_after_secs.max(1)),
        )
    }

    /// `503 Service Unavailable` with `Retry-After >= 1`.
    #[must_use]
    pub fn service_unavailable(msg: impl Into<String>, retry_after_secs: u64) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            msg,
            Some(retry_after_secs.max(1)),
        )
    }

    /// `500 Internal Server Error`.
    #[must_use]
    pub fn internal(msg: impl Into<String>) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            msg,
            None,
        )
    }

    /// `504 Gateway Timeout`.
    #[must_use]
    pub fn timeout(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::GATEWAY_TIMEOUT, "timeout_error", msg, None)
    }

    /// Converts a [`RuntimeError`] from `tensa-runtime` into the canonical HTTP error envelope.
    #[must_use]
    pub fn from_runtime_error(err: RuntimeError) -> Self {
        match err {
            RuntimeError::ModelNotFound(_) => Self::not_found(err.to_string()),
            RuntimeError::MemoryBudgetExceeded { retry_after_s, .. } => {
                Self::service_unavailable(err.to_string(), retry_after_s)
            }
            RuntimeError::ModelBusy { .. } => Self::overloaded(err.to_string()),
            RuntimeError::InvalidArgument(_) => Self::bad_request(err.to_string()),
            _ => Self::internal(err.to_string()),
        }
    }

    /// Serializes the OpenAI/Anthropic-compatible JSON error body.
    #[must_use]
    pub fn error_envelope(&self) -> Value {
        json!({
            "type": "error",
            "error": { "type": self.kind, "message": self.message, "code": self.kind }
        })
    }
}

impl fmt::Display for ChatApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}): {}", self.status, self.kind, self.message)
    }
}

impl std::error::Error for ChatApiError {}

impl IntoResponse for ChatApiError {
    fn into_response(self) -> Response {
        let mut resp = (self.status, Json(self.error_envelope())).into_response();
        if let Some(secs) = self.retry_after_secs
            && let Ok(val) = HeaderValue::from_str(&secs.to_string())
        {
            resp.headers_mut().insert(header::RETRY_AFTER, val);
        }
        resp
    }
}

/// Token usage summary shared across OpenAI and Anthropic responses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChatUsage {
    /// Prompt tokens processed (including any prefix-cache hits).
    pub prompt_tokens: usize,
    /// Generated completion tokens.
    pub completion_tokens: usize,
    /// Prompt tokens served from prefix cache.
    pub cached_tokens: usize,
}

impl ChatUsage {
    /// Total tokens (`prompt_tokens + completion_tokens`, saturating).
    #[must_use]
    pub const fn total_tokens(self) -> usize {
        self.prompt_tokens.saturating_add(self.completion_tokens)
    }
}

/// Normalized tool declaration shared across OpenAI and Anthropic request parsers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedToolDef {
    /// Function/tool name.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Optional JSON Schema parameters/input_schema object.
    pub parameters: Option<Value>,
}

/// Normalized tool-choice directive shared across OpenAI and Anthropic handlers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ResolvedToolChoice {
    /// Model decides whether to invoke tools.
    #[default]
    Auto,
    /// Disable tool calling for this turn.
    None,
    /// Require at least one declared tool call.
    Required,
    /// Require calling one specific declared tool.
    Named(String),
}

/// Normalized function tool call emitted by a chat model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatToolCall {
    /// Tool call ID (if empty, protocol builders synthesize a fresh ID).
    pub id: String,
    /// Function name.
    pub name: String,
    /// Parsed JSON arguments object or value.
    pub arguments: Value,
}

/// Normalized generation stop reason mapped to both OpenAI and Anthropic wire strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFinishReason {
    /// Natural end-of-turn / EOS stop.
    Stop,
    /// Matched a caller-provided stop sequence.
    StopSequence,
    /// Stopped to invoke one or more declared tools.
    ToolCalls,
    /// Reached `max_tokens`, context window limit, or repetition guard.
    Length,
    /// Cancelled by client disconnect or server shutdown.
    Cancelled,
}

impl ChatFinishReason {
    /// OpenAI `finish_reason` wire string.
    #[must_use]
    pub const fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop | Self::StopSequence | Self::Cancelled => "stop",
            Self::ToolCalls => "tool_calls",
            Self::Length => "length",
        }
    }

    /// Anthropic `stop_reason` wire string.
    #[must_use]
    pub const fn as_anthropic_str(self) -> &'static str {
        match self {
            Self::Stop | Self::Cancelled => "end_turn",
            Self::StopSequence => "stop_sequence",
            Self::ToolCalls => "tool_use",
            Self::Length => "max_tokens",
        }
    }

    /// Parses a backend string reason into a [`ChatFinishReason`].
    #[must_use]
    pub fn from_wire_str(reason: &str, has_matched_stop: bool) -> Self {
        match reason {
            "tool_calls" | "tool_use" => Self::ToolCalls,
            "length" | "max_tokens" => Self::Length,
            "cancelled" => Self::Cancelled,
            "stop_sequence" => Self::StopSequence,
            _ if has_matched_stop => Self::StopSequence,
            _ => Self::Stop,
        }
    }
}

/// Normalized completed chat/completion output rendered by OpenAI and Anthropic builders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatCompletionOutput {
    /// Visible assistant response text.
    pub text: String,
    /// Optional chain-of-thought / reasoning channel text.
    pub reasoning: String,
    /// Structured tool calls emitted during this turn.
    pub tool_calls: Vec<ChatToolCall>,
    /// Terminal stop reason.
    pub finish_reason: ChatFinishReason,
    /// Exact stop sequence matched, when `finish_reason == ChatFinishReason::StopSequence`.
    pub matched_stop: Option<String>,
    /// Prompt/completion/cached token counts.
    pub usage: ChatUsage,
}

/// Incremental streaming delta emitted by a chat generation worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatStreamDelta {
    /// Visible assistant text fragment.
    Text(String),
    /// Reasoning / thinking fragment.
    Reasoning(String),
    /// Complete structured tool call.
    ToolCall(ChatToolCall),
}

/// Normalized event stream consumed by shared OpenAI and Anthropic SSE builders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatStreamEvent {
    /// Incremental output delta.
    Delta(ChatStreamDelta),
    /// Normal completion summary.
    Done(ChatCompletionOutput),
    /// Terminal error.
    Error(ChatApiError),
}

/// Zero-overhead async source of streaming events implemented by both bounded and unbounded Tokio
/// channels so SSE builders never require extra forwarding tasks.
pub trait ChatEventSource: Send + 'static {
    /// Underlying channel item type.
    type Item: Send + 'static;

    /// Polls for the next event item.
    fn poll_next_item(&mut self, cx: &mut Context<'_>) -> Poll<Option<Self::Item>>;
}

impl<T: Send + 'static> ChatEventSource for mpsc::Receiver<T> {
    type Item = T;
    fn poll_next_item(&mut self, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.poll_recv(cx)
    }
}

impl<T: Send + 'static> ChatEventSource for mpsc::UnboundedReceiver<T> {
    type Item = T;
    fn poll_next_item(&mut self, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.poll_recv(cx)
    }
}

pub(crate) async fn recv_with_shutdown<S: ChatEventSource>(
    rx: &mut S,
    shutdown_rx: &mut Option<watch::Receiver<bool>>,
) -> Option<Option<S::Item>> {
    let recv = std::future::poll_fn(|cx| rx.poll_next_item(cx));
    if let Some(srx) = shutdown_rx.as_mut() {
        tokio::select! {
            biased;
            _ = tensa_server::wait_shutdown_rx(srx) => None,
            ev = recv => Some(ev),
        }
    } else {
        Some(recv.await)
    }
}

pub(crate) trait SseEventEncoder: Send + 'static {
    fn push_initial(&mut self, _out: &mut VecDeque<Event>) {}
    fn on_delta(&mut self, delta: ChatStreamDelta, out: &mut VecDeque<Event>);
    fn on_done(&mut self, done: ChatCompletionOutput, out: &mut VecDeque<Event>);
    fn on_error(&mut self, err: ChatApiError, out: &mut VecDeque<Event>);
    fn on_eof(&mut self, out: &mut VecDeque<Event>);
}

pub(crate) fn drive_sse_stream<S, F, E>(
    rx: S,
    shutdown_rx: Option<watch::Receiver<bool>>,
    guard: Option<RequestLifecycleGuard>,
    keep_alive_secs: Option<u64>,
    map_event: F,
    mut encoder: E,
) -> Response
where
    S: ChatEventSource,
    F: FnMut(S::Item) -> Option<ChatStreamEvent> + Send + 'static,
    E: SseEventEncoder,
{
    let keep_alive = keep_alive_secs.map_or_else(KeepAlive::default, |s| {
        KeepAlive::new().interval(Duration::from_secs(s))
    });
    let mut pending = VecDeque::new();
    encoder.push_initial(&mut pending);

    struct Driver<S, F, E> {
        rx: S,
        shutdown_rx: Option<watch::Receiver<bool>>,
        guard: Option<RequestLifecycleGuard>,
        map_event: F,
        encoder: E,
        pending: VecDeque<Event>,
        done: bool,
    }

    let init = Driver {
        rx,
        shutdown_rx,
        guard,
        map_event,
        encoder,
        pending,
        done: false,
    };

    let sse_stream = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.done {
                return None;
            }
            let next = recv_with_shutdown(&mut st.rx, &mut st.shutdown_rx).await?;
            let Some(raw) = next else {
                if let Some(g) = st.guard.as_mut() {
                    g.mark_completed();
                }
                st.encoder.on_eof(&mut st.pending);
                st.done = true;
                continue;
            };
            let Some(ev) = (st.map_event)(raw) else {
                continue;
            };
            match ev {
                ChatStreamEvent::Delta(delta) => st.encoder.on_delta(delta, &mut st.pending),
                ChatStreamEvent::Done(done) => {
                    if let Some(g) = st.guard.as_mut() {
                        g.mark_completed();
                    }
                    st.encoder.on_done(done, &mut st.pending);
                    st.done = true;
                }
                ChatStreamEvent::Error(err) => {
                    if let Some(g) = st.guard.as_mut() {
                        g.mark_failed();
                    }
                    st.encoder.on_error(err, &mut st.pending);
                    st.done = true;
                }
            }
        }
    });

    Sse::new(sse_stream).keep_alive(keep_alive).into_response()
}

/// Canonical runtime backend metadata & lifecycle interface shared across built-in chat states.
pub trait ChatEngineBackend: fmt::Debug + Send + Sync {
    /// Short model family label used for Prometheus metric prefixes.
    fn family(&self) -> &'static str;
    /// Default registered model ID for this backend.
    fn default_model_id(&self) -> &str;
    /// Returns `true` when `requested` targets a model served by this backend.
    fn matches_model(&self, requested: &str) -> bool;
    /// Shared lock-free Prometheus metrics registry.
    fn metrics(&self) -> &ChatMetricsCounters;
    /// Server shutdown signal observed by active HTTP/SSE requests.
    fn shutdown_signal(&self) -> &ShutdownSignal;

    /// Returns `503 Service Unavailable` when the host has begun graceful shutdown.
    fn check_not_shutting_down(&self) -> Result<(), ChatApiError> {
        if *self.shutdown_signal().subscribe().borrow() {
            return Err(ChatApiError::service_unavailable("server shutting down", 1));
        }
        Ok(())
    }
}

/// Lock-free Prometheus telemetry registry shared across chat model serving backends.
#[derive(Debug, Default)]
pub struct ChatMetricsCounters {
    pub(crate) counters: Arc<ChatCounters>,
    last_active_gpu_bytes: AtomicU64,
    prefix_cache_hits: AtomicU64,
    prefix_cache_hit_tokens: AtomicU64,
    speculative_draft_tokens: AtomicU64,
    speculative_accepted_tokens: AtomicU64,
}

impl ChatMetricsCounters {
    /// Creates a zeroed metrics registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Underlying `tensa-server` [`ChatCounters`] handle.
    #[must_use]
    pub fn counters(&self) -> &Arc<ChatCounters> {
        &self.counters
    }

    /// Increments active in-flight HTTP requests.
    pub fn inc_in_flight(&self) {
        self.counters.inc_in_flight();
    }

    /// Decrements active in-flight HTTP requests.
    pub fn dec_in_flight(&self) {
        self.counters.dec_in_flight();
    }

    /// Records a failed inference request.
    pub fn record_failure(&self) {
        self.counters.record_failure();
    }

    /// Records a cancelled inference request.
    pub fn record_cancelled(&self) {
        self.counters.record_cancelled();
    }

    /// Records token counts and latencies for a completed or cancelled generation.
    pub fn record_generation(
        &self,
        prompt_tokens: usize,
        cached_prefix_tokens: usize,
        generated_tokens: usize,
        ttft_secs: f64,
        decode_secs: f64,
        cancelled: bool,
    ) {
        self.counters.record_generation(
            prompt_tokens,
            cached_prefix_tokens.min(prompt_tokens),
            generated_tokens,
            ttft_secs,
            decode_secs,
            cancelled,
        );
    }

    /// Records a prefix cache hit skipping `hit_tokens` prefill tokens.
    pub fn record_prefix_cache_hit(&self, hit_tokens: usize) {
        if hit_tokens > 0 {
            self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
            self.prefix_cache_hit_tokens
                .fetch_add(hit_tokens as u64, Ordering::Relaxed);
        }
    }

    /// Records speculative verification draft/accept counts.
    pub fn record_speculative(&self, drafted: usize, accepted: usize) {
        self.speculative_draft_tokens
            .fetch_add(drafted as u64, Ordering::Relaxed);
        self.speculative_accepted_tokens
            .fetch_add(accepted.min(drafted) as u64, Ordering::Relaxed);
    }

    /// Cumulative prefix cache hits recorded across pool + snapshot cache.
    #[must_use]
    pub fn prefix_cache_hits(&self) -> u64 {
        self.prefix_cache_hits
            .load(Ordering::Relaxed)
            .max(self.counters.snapshot().prefix_cache_hits_total)
    }

    /// Cumulative prompt tokens skipped via prefix cache hits.
    #[must_use]
    pub fn prefix_cache_hit_tokens(&self) -> u64 {
        self.prefix_cache_hit_tokens
            .load(Ordering::Relaxed)
            .max(self.counters.snapshot().cached_prefix_tokens_total)
    }

    /// Cumulative speculative draft tokens proposed.
    #[must_use]
    pub fn speculative_draft_tokens(&self) -> u64 {
        self.speculative_draft_tokens.load(Ordering::Relaxed)
    }

    /// Cumulative speculative draft tokens accepted.
    #[must_use]
    pub fn speculative_accepted_tokens(&self) -> u64 {
        self.speculative_accepted_tokens.load(Ordering::Relaxed)
    }

    /// Updates the latest resident GPU memory footprint gauge.
    pub fn set_active_gpu_bytes(&self, bytes: u64) {
        self.last_active_gpu_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Renders all metrics in Prometheus exposition text format (`0.0.4`) under `family`.
    #[must_use]
    pub fn render_prometheus(&self, family: &str) -> String {
        tensa_server::chat_metrics::single(family, self.samples())
    }

    /// Builds typed Prometheus samples for multi-checkpoint aggregation.
    #[must_use]
    pub fn samples(&self) -> Samples {
        let mut samples = self.counters.samples();
        samples.extend([
            (
                "active_gpu_bytes",
                Sample::Observation(
                    self.last_active_gpu_bytes
                        .load(Ordering::Relaxed)
                        .to_string(),
                ),
            ),
            (
                "prefix_cache_hit_tokens_total",
                Sample::Counter(self.prefix_cache_hit_tokens()),
            ),
            (
                "speculative_draft_tokens_total",
                Sample::Counter(self.speculative_draft_tokens()),
            ),
            (
                "speculative_accepted_tokens_total",
                Sample::Counter(self.speculative_accepted_tokens()),
            ),
        ]);
        samples
    }
}

/// RAII bounded queue slot guard releasing its slot unconditionally on drop.
#[derive(Debug)]
pub struct QueueGuard {
    queued: Arc<AtomicUsize>,
}

impl QueueGuard {
    /// Atomically reserves a slot if `*counter < max_queued`; otherwise returns `429 Overloaded`.
    ///
    /// # Errors
    ///
    /// Returns [`ChatApiError::overloaded`] when `max_queued` slots are already occupied.
    pub fn try_acquire(
        counter: &Arc<AtomicUsize>,
        max_queued: usize,
        overloaded_msg: impl Into<String>,
    ) -> Result<Self, ChatApiError> {
        counter
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                (cur < max_queued).then_some(cur + 1)
            })
            .map(|_| Self {
                queued: Arc::clone(counter),
            })
            .map_err(|_| ChatApiError::overloaded(overloaded_msg))
    }

    /// Directly wraps a manually incremented queue counter (used by actor unit tests).
    #[must_use]
    pub fn from_raw(queued: Arc<AtomicUsize>) -> Self {
        Self { queued }
    }
}

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.queued.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII HTTP/SSE request lifecycle guard tracking `in_flight_requests` and cancellation.
#[derive(Debug)]
pub struct RequestLifecycleGuard {
    cancel: Arc<AtomicBool>,
    counters: Arc<ChatCounters>,
    record_cancel_on_incomplete: bool,
    completed: bool,
}

impl RequestLifecycleGuard {
    /// Increments in-flight metrics now; on drop, sets `cancel = true` and decrements in-flight.
    #[must_use]
    pub fn new_cancel_on_drop(cancel: Arc<AtomicBool>, counters: Arc<ChatCounters>) -> Self {
        counters.inc_in_flight();
        Self {
            cancel,
            counters,
            record_cancel_on_incomplete: false,
            completed: false,
        }
    }

    /// Increments in-flight metrics now; if dropped incomplete, sets `cancel = true` and records
    /// a cancelled request.
    #[must_use]
    pub fn new_track_incomplete(cancel: Arc<AtomicBool>, counters: Arc<ChatCounters>) -> Self {
        counters.inc_in_flight();
        Self {
            cancel,
            counters,
            record_cancel_on_incomplete: true,
            completed: false,
        }
    }

    /// Marks the request as completed cleanly.
    pub fn mark_completed(&mut self) {
        self.completed = true;
    }

    /// Marks the request as failed cleanly (recording a failure once when tracking incomplete).
    pub fn mark_failed(&mut self) {
        if !self.completed {
            self.completed = true;
            if self.record_cancel_on_incomplete {
                self.counters.record_failure();
            }
        }
    }
}

impl Drop for RequestLifecycleGuard {
    fn drop(&mut self) {
        if self.record_cancel_on_incomplete {
            if !self.completed {
                self.cancel.store(true, Ordering::Release);
                self.counters.record_cancelled();
            }
        } else {
            self.cancel.store(true, Ordering::Release);
        }
        self.counters.dec_in_flight();
    }
}

/// Lightweight SplitMix64 PRNG for per-slot stochastic sampling (`draw in [0, 1)`).
#[derive(Debug, Clone)]
pub struct SlotRng(u64);

impl SlotRng {
    /// Creates a new PRNG seeded from an explicit `seed` or a timestamp/slot mix.
    #[must_use]
    pub fn new(seed: Option<u64>, slot_id: u64) -> Self {
        let base = seed.unwrap_or_else(|| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos() as u64);
            nanos ^ slot_id.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        });
        Self(base.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    /// Current internal 64-bit state.
    #[must_use]
    pub const fn seed_u64(&self) -> u64 {
        self.0
    }

    /// Advances the PRNG and returns a uniformly distributed `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.0)
    }

    /// Advances the PRNG and returns a uniform `f32` in `[0.0, 1.0)`.
    #[allow(clippy::cast_precision_loss)]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0_f32 / ((1u32 << 24) as f32))
    }
}

/// Owned O(1)-amortized incremental UTF-8 token decoder avoiding `U+FFFD` split corruption when
/// multi-byte UTF-8 characters span multiple BPE tokens.
#[derive(Debug, Default, Clone)]
pub struct OwnedIncrementalDecoder {
    anchor: Option<u32>,
    anchor_text: String,
    pending: Vec<u32>,
}

impl OwnedIncrementalDecoder {
    /// Creates an empty incremental decoder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_window<E>(&self, decode: &impl Fn(&[u32]) -> Result<String, E>) -> Result<String, E> {
        let mut win = Vec::with_capacity(self.pending.len() + 1);
        if let Some(a) = self.anchor {
            win.push(a);
        }
        win.extend_from_slice(&self.pending);
        decode(&win)
    }

    /// Pushes one token ID and returns the newly completed valid UTF-8 delta.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by `decode`.
    pub fn push<E>(
        &mut self,
        tok: u32,
        decode: impl Fn(&[u32]) -> Result<String, E>,
    ) -> Result<String, E> {
        self.pending.push(tok);
        let full = self.decode_window(&decode)?;
        if full.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        let delta = match full.strip_prefix(self.anchor_text.as_str()) {
            Some(d) => d.to_owned(),
            None => decode(&self.pending)?,
        };
        let last = self.pending.last().copied();
        self.pending.clear();
        if let Some(t) = last {
            let single = decode(&[t])?;
            if !single.contains('\u{FFFD}') {
                self.anchor = Some(t);
                self.anchor_text = single;
            } else {
                self.anchor = None;
                self.anchor_text.clear();
            }
        }
        Ok(delta)
    }

    /// Flushes any trailing incomplete UTF-8 token buffer at EOS.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by `decode`.
    pub fn flush<E>(&mut self, decode: impl Fn(&[u32]) -> Result<String, E>) -> Result<String, E> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        let full = self.decode_window(&decode)?;
        let delta = match full.strip_prefix(self.anchor_text.as_str()) {
            Some(d) => d.to_owned(),
            None => decode(&self.pending)?,
        };
        self.pending.clear();
        Ok(delta)
    }
}

/// Streaming stop-sequence tracker with exact UTF-8-safe lookahead buffering.
#[derive(Debug, Clone, Default)]
pub struct StopSequenceTracker {
    stops: Vec<String>,
    max_hold_bytes: usize,
    buf: String,
    matched: Option<String>,
}

impl StopSequenceTracker {
    /// Creates a new tracker from `stop_sequences` (ignoring empty strings).
    #[must_use]
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let stops: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_hold_bytes = stops
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        Self {
            stops,
            max_hold_bytes,
            buf: String::new(),
            matched: None,
        }
    }

    /// Returns the matched stop sequence once a match has occurred.
    #[must_use]
    pub fn matched_stop(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// Returns `true` once any configured stop sequence has matched.
    #[must_use]
    pub const fn hit_stop(&self) -> bool {
        self.matched.is_some()
    }

    /// Appends a UTF-8 delta `piece` and returns `(safe_visible_text, hit_stop)`.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.matched.is_some() {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (piece.to_owned(), false);
        }
        self.buf.push_str(piece);

        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stops {
            if let Some(pos) = self.buf.find(stop.as_str()) {
                let replace = earliest
                    .is_none_or(|(bp, bs)| pos < bp || (pos == bp && stop.len() > bs.len()));
                if replace {
                    earliest = Some((pos, stop.as_str()));
                }
            }
        }
        if let Some((pos, stop)) = earliest {
            let visible = self.buf[..pos].to_owned();
            self.matched = Some(stop.to_owned());
            self.buf.clear();
            return (visible, true);
        }

        let search_floor = self.buf.len().saturating_sub(self.max_hold_bytes);
        let hold_start = self
            .buf
            .char_indices()
            .find(|&(idx, _)| {
                idx >= search_floor && self.stops.iter().any(|s| s.starts_with(&self.buf[idx..]))
            })
            .map_or(self.buf.len(), |(idx, _)| idx);

        if hold_start == 0 {
            return (String::new(), false);
        }
        let visible = self.buf[..hold_start].to_owned();
        self.buf.drain(..hold_start);
        (visible, false)
    }

    /// Flushes any buffered partial-prefix text on EOS.
    pub fn finish(&mut self) -> String {
        if self.matched.is_some() {
            self.buf.clear();
            return String::new();
        }
        std::mem::take(&mut self.buf)
    }
}
