//! Low-overhead Perfetto / Chrome Trace JSON profiler recording multi-track CPU, GPU compute,
//! H2D transfer, distributed communication, and allocator memory-watermark events
//! (`clade:DES-545` §5.3, `clade:PLAN-125` PR-8.2).
//!
//! When inactive (default), [`trace_span`] and [`profiler_record_counter`] perform a single
//! `AtomicBool::load(Ordering::Relaxed)` check (`< 1 ns` overhead, zero clock reads, zero locks).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    path::Path,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

use serde::{Deserialize, Serialize};

use crate::error::{BackendError, Result};

/// Default ring-buffer capacity (events) preventing unbounded memory growth on long runs.
pub const DEFAULT_PROFILER_MAX_EVENTS: usize = 262_144;

/// Logical timeline track displayed in Perfetto / Chrome `chrome://tracing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceTrack {
    /// Host CPU orchestration, dataloader, and autograd dispatch.
    Cpu,
    /// Primary GPU compute stream (kernels, GEMM, CUDA Graph replay).
    Compute,
    /// Auxiliary H2D / D2H pinned DMA transfer stream.
    H2d,
    /// Multi-GPU collective communication stream (NCCL AllReduce / ReduceScatter / AllGather).
    Comm,
    /// CachingAllocator live/peak memory counters.
    Allocator,
}

impl TraceTrack {
    /// Numeric thread-track ID (`tid`) in Chrome Trace JSON.
    #[must_use]
    pub const fn tid(self) -> u32 {
        match self {
            Self::Cpu => 1,
            Self::Compute => 2,
            Self::H2d => 3,
            Self::Comm => 4,
            Self::Allocator => 5,
        }
    }

    /// Human-readable track name shown in Perfetto UI.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU / Host",
            Self::Compute => "GPU Compute Stream",
            Self::H2d => "H2D / D2H DMA Stream",
            Self::Comm => "Distributed Comm Stream",
            Self::Allocator => "Device Memory Allocator",
        }
    }
}

/// One Chrome Trace Event Format record (supports `"X"` Complete, `"C"` Counter, and `"M"`
/// Metadata events).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChromeTraceEvent {
    /// Event display name.
    pub name: String,
    /// Category string.
    pub cat: String,
    /// Phase (`"X"`, `"C"`, `"M"`).
    pub ph: String,
    /// Timestamp in microseconds relative to profiler start.
    pub ts: f64,
    /// Duration in microseconds (only for `"X"` Complete events).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dur: Option<f64>,
    /// Process ID (`1`).
    pub pid: u32,
    /// Track / thread ID matching [`TraceTrack::tid`].
    pub tid: u32,
    /// Optional structured key-value arguments (or counter series for `"C"` events).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub args: BTreeMap<String, serde_json::Value>,
}

/// Top-level Chrome Trace JSON document loadable directly in `ui.perfetto.dev` and
/// `chrome://tracing`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChromeTraceDocument {
    /// Chronological list of trace events (prefixed with track-name metadata entries).
    pub trace_events: Vec<ChromeTraceEvent>,
    /// Preferred Perfetto display unit.
    pub display_time_unit: String,
}

#[derive(Debug)]
struct ProfilerState {
    session_id: u64,
    origin: Instant,
    max_events: usize,
    events: VecDeque<ChromeTraceEvent>,
    dropped_events: u64,
}

impl ProfilerState {
    fn new(max_events: usize) -> Self {
        Self {
            session_id: 0,
            origin: Instant::now(),
            max_events: max_events.max(64),
            events: VecDeque::with_capacity(4096),
            dropped_events: 0,
        }
    }

    fn push(&mut self, ev: ChromeTraceEvent) {
        if self.events.len() >= self.max_events {
            self.events.pop_front();
            self.dropped_events = self.dropped_events.saturating_add(1);
        }
        self.events.push_back(ev);
    }
}

static PROFILER_ENABLED: AtomicBool = AtomicBool::new(false);
static PROFILER_SESSION_ID: AtomicU64 = AtomicU64::new(0);
static PROFILER_STATE: OnceLock<Mutex<ProfilerState>> = OnceLock::new();

fn state() -> &'static Mutex<ProfilerState> {
    PROFILER_STATE.get_or_init(|| Mutex::new(ProfilerState::new(DEFAULT_PROFILER_MAX_EVENTS)))
}

/// Returns `true` if global Perfetto profiling is active.
#[inline]
#[must_use]
pub fn profiler_is_enabled() -> bool {
    PROFILER_ENABLED.load(Ordering::Relaxed)
}

/// Starts (or restarts) global trace collection, clearing prior buffered events and resetting
/// `t = 0` under a fresh monotonic session ID.
pub fn profiler_start() {
    profiler_start_with_capacity(DEFAULT_PROFILER_MAX_EVENTS);
}

/// Starts global trace collection with a custom ring-buffer event cap.
pub fn profiler_start_with_capacity(max_events: usize) {
    let mut guard = state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let sid = PROFILER_SESSION_ID
        .fetch_add(1, Ordering::AcqRel)
        .wrapping_add(1);
    guard.session_id = sid;
    guard.origin = Instant::now();
    guard.max_events = max_events.max(64);
    guard.events.clear();
    guard.dropped_events = 0;
    PROFILER_ENABLED.store(true, Ordering::Release);
}

/// Stops global trace collection without discarding collected events.
pub fn profiler_stop() {
    PROFILER_ENABLED.store(false, Ordering::Release);
}

/// Returns the number of events evicted from the ring buffer during the active/last session.
#[must_use]
pub fn profiler_dropped_events() -> u64 {
    state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .dropped_events
}

/// Panic-safe RAII guard that starts profiling on creation and guarantees [`profiler_stop`] runs
/// on [`Drop`] (preventing leaked `PROFILER_ENABLED = true` on early `?` returns or panics).
#[derive(Debug)]
pub struct ProfilerSessionGuard {
    active: bool,
}

impl ProfilerSessionGuard {
    /// Starts a scoped profiling session with default ring-buffer capacity.
    #[must_use]
    pub fn start() -> Self {
        profiler_start();
        Self { active: true }
    }

    /// Stops profiling early and exports the collected trace to `path`.
    ///
    /// # Errors
    /// Propagates JSON serialization or filesystem write errors.
    pub fn finish_and_export(mut self, path: &Path) -> Result<usize> {
        if self.active {
            profiler_stop();
            self.active = false;
        }
        profiler_export_chrome_json(path)
    }
}

impl Drop for ProfilerSessionGuard {
    fn drop(&mut self) {
        if self.active {
            profiler_stop();
            self.active = false;
        }
    }
}

/// RAII trace span emitting a Chrome `"X"` Complete event upon [`Drop`] when profiling is active.
///
/// When profiling is disabled, `start` is `None` (zero clock reads, zero locks).
#[derive(Debug)]
pub struct TraceSpan {
    start: Option<Instant>,
    session_id: u64,
    track: TraceTrack,
    name: &'static str,
    cat: &'static str,
}

impl Drop for TraceSpan {
    fn drop(&mut self) {
        let Some(start) = self.start else {
            return;
        };
        if !profiler_is_enabled() {
            return;
        }
        let end = Instant::now();
        let dur_us = end.saturating_duration_since(start).as_secs_f64() * 1e6;
        let mut guard = state()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Discard spans that straddle a `profiler_start()` session restart to avoid `ts = 0` skew.
        if guard.session_id != self.session_id {
            return;
        }
        let ts_us = start.saturating_duration_since(guard.origin).as_secs_f64() * 1e6;
        guard.push(ChromeTraceEvent {
            name: self.name.to_owned(),
            cat: self.cat.to_owned(),
            ph: "X".to_owned(),
            ts: ts_us,
            dur: Some(dur_us),
            pid: 1,
            tid: self.track.tid(),
            args: BTreeMap::new(),
        });
    }
}

/// Begins a low-overhead RAII trace span on `track`. When profiling is disabled, returns a
/// zero-cost inactive handle without reading clocks or taking locks.
#[inline]
#[must_use]
pub fn trace_span(track: TraceTrack, name: &'static str) -> TraceSpan {
    trace_span_cat(track, "tensa", name)
}

/// Begins a low-overhead RAII trace span on `track` with an explicit Perfetto category `cat`.
#[inline]
#[must_use]
pub fn trace_span_cat(track: TraceTrack, cat: &'static str, name: &'static str) -> TraceSpan {
    if !profiler_is_enabled() {
        return TraceSpan {
            start: None,
            session_id: 0,
            track,
            name,
            cat,
        };
    }
    TraceSpan {
        start: Some(Instant::now()),
        session_id: PROFILER_SESSION_ID.load(Ordering::Acquire),
        track,
        name,
        cat,
    }
}

/// Records an explicit pre-timed span (ignores non-finite `dur_us` so JSON stays valid).
pub fn profiler_record_span(
    track: TraceTrack,
    cat: &str,
    name: &str,
    dur_us: f64,
    args: BTreeMap<String, serde_json::Value>,
) {
    if !profiler_is_enabled() || !dur_us.is_finite() {
        return;
    }
    let now = Instant::now();
    let mut guard = state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let end_us = now.saturating_duration_since(guard.origin).as_secs_f64() * 1e6;
    let clamped_dur = dur_us.max(0.0);
    let ts_us = (end_us - clamped_dur).max(0.0);
    guard.push(ChromeTraceEvent {
        name: name.to_owned(),
        cat: cat.to_owned(),
        ph: "X".to_owned(),
        ts: ts_us,
        dur: Some(clamped_dur),
        pid: 1,
        tid: track.tid(),
        args,
    });
}

/// Records a Perfetto `"C"` Counter sample (e.g. `allocator_live_bytes`, `peak_live_bytes`).
/// Non-finite (`NaN`/`Inf`) samples are ignored so Perfetto JSON never contains `null` values.
pub fn profiler_record_counter(name: &str, series_key: &str, value: f64) {
    if !profiler_is_enabled() || !value.is_finite() {
        return;
    }
    let now = Instant::now();
    let mut guard = state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ts_us = now.saturating_duration_since(guard.origin).as_secs_f64() * 1e6;
    let mut args = BTreeMap::new();
    args.insert(series_key.to_owned(), serde_json::json!(value));
    guard.push(ChromeTraceEvent {
        name: name.to_owned(),
        cat: "memory".to_owned(),
        ph: "C".to_owned(),
        ts: ts_us,
        dur: None,
        pid: 1,
        tid: TraceTrack::Allocator.tid(),
        args,
    });
}

/// Snapshots all buffered trace events into a Perfetto / Chrome Trace JSON document including
/// thread-track metadata (`"M"` events) and ring-buffer `droppedEvents` count.
#[must_use]
pub fn profiler_snapshot_document() -> ChromeTraceDocument {
    let guard = state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut trace_events = Vec::with_capacity(guard.events.len() + 6);

    let mut proc_args = BTreeMap::new();
    proc_args.insert("name".to_owned(), serde_json::json!("tensa"));
    proc_args.insert(
        "droppedEvents".to_owned(),
        serde_json::json!(guard.dropped_events),
    );
    trace_events.push(ChromeTraceEvent {
        name: "process_name".to_owned(),
        cat: "__metadata".to_owned(),
        ph: "M".to_owned(),
        ts: 0.0,
        dur: None,
        pid: 1,
        tid: 0,
        args: proc_args,
    });
    for track in [
        TraceTrack::Cpu,
        TraceTrack::Compute,
        TraceTrack::H2d,
        TraceTrack::Comm,
        TraceTrack::Allocator,
    ] {
        let mut args = BTreeMap::new();
        args.insert("name".to_owned(), serde_json::json!(track.label()));
        trace_events.push(ChromeTraceEvent {
            name: "thread_name".to_owned(),
            cat: "__metadata".to_owned(),
            ph: "M".to_owned(),
            ts: 0.0,
            dur: None,
            pid: 1,
            tid: track.tid(),
            args,
        });
    }
    trace_events.extend(guard.events.iter().cloned());

    ChromeTraceDocument {
        trace_events,
        display_time_unit: "ms".to_owned(),
    }
}

/// Exports the current profiler buffer to a standard Perfetto / Chrome Trace JSON file at `path`.
///
/// # Errors
/// Propagates JSON serialization or filesystem write errors.
#[allow(clippy::disallowed_methods)]
pub fn profiler_export_chrome_json(path: &Path) -> Result<usize> {
    let doc = profiler_snapshot_document();
    let count = doc.trace_events.len();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let payload =
        serde_json::to_vec_pretty(&doc).map_err(|e| BackendError::Io(std::io::Error::other(e)))?;
    std::fs::write(path, payload)?;
    Ok(count)
}
