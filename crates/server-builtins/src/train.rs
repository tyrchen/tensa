//! Interactive 7-primitive Causal LM Trainer HTTP/SSE API (`/v1/train/sessions/*`, Stage B).
//!
//! Exposes composable training primitives backed by [`tensa_lm_train::CausalLoraTrainer`] and
//! [`tensa_lm_train::CausalSampler`] isolated in dedicated per-session GPU worker actors (never
//! blocking Tokio worker threads):
//! 1. `POST /v1/train/sessions/{id}/forward` — `weights = "current" | "base" | "snapshot:<name>"`
//! 2. `POST /v1/train/sessions/{id}/forward_backward` — `cross_entropy` or custom `linear`
//!    per-token coefficients (`\partial L / \partial \log \pi(y_t)`), packed varlen micro-batching,
//!    and sequential `seq` idempotency
//! 3. `POST /v1/train/sessions/{id}/optim_step` — FP32 / 8-bit AdamW + LoRA+ + global grad clip
//! 4. `POST /v1/train/sessions/{id}/sample` — single-process zero-copy KV-cached rollouts returning
//!    exact `completionIds`, `samplingLogprobs`, and Shannon `entropies`
//! 5. `POST /v1/train/sessions/{id}/snapshot` & `/restore` (+ `DELETE .../snapshots/{name}`)
//! 6. `POST /v1/train/sessions/{id}/save_state` & `/load_state` — atomic BLAKE3 full-state resume
//! 7. `POST /v1/train/sessions/{id}/export` — standard HuggingFace PEFT adapter export
//!
//! Plus session lifecycle (`POST/GET /v1/train/sessions`, `GET/DELETE /v1/train/sessions/{id}`)
//! and live SSE telemetry (`GET /v1/train/sessions/{id}/events`).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashSet},
    convert::Infallible,
    path::{Component, Path as FsPath, PathBuf},
    sync::{
        Arc, Condvar, Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{delete, get, post},
};
use dashmap::DashMap;
use futures_util::stream;
use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tensa_lm_train::{
    AdvantageMode, BaseQuantMode, BeforeAfterSample, CausalExample, CausalLmConfig,
    CausalLmInferenceEngine, CausalLmModel, CausalLoraConfig, CausalLoraTrainer, CausalSampler,
    ChatMessage, DetectedDatasetKind, GenerativeGrpoConfig, GenerativeGrpoTrainer,
    LoraAdapterSnapshot, LoraTarget, MetricRecord, MetricsWriter, ModelCardSpec, RewardVerifier,
    RlCollapseMonitor, SamplingParams, SftJobConfig, SftJobReport, SplitMix64, TrainJobEvent,
    clean_sft_dataset_to_jsonl, compute_tokenizer_fingerprint, count_jsonl_examples,
    default_tok_cache_dir, derive_auto_sft_config, detect_dataset_kind, dpo_step_batch_with_ref,
    estimate_auto_max_seq_len, eval_dpo_dataset_with_ref, load_dpo_dataset, load_grpo_dataset,
    load_or_build_tokenized_dataset, load_sft_jsonl_with_template, merge_peft_to_safetensors,
    preview_dataset_samples, read_peft_adapter_metadata, run_sft_job_dataset, write_model_card,
};
use tensa_ops::CCE_IGNORE_INDEX;
use tensa_server::{TensaServerState, routes::api_error, wait_shutdown_rx};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, broadcast, mpsc, oneshot};
use uuid::Uuid;

use crate::hf_hub::{
    DEFAULT_HF_ENDPOINT, HfDatasetPullOptions, HfDatasetSpec, PushHubOptions,
    default_hf_models_cache_root, download_hf_model_snapshot, push_to_hf_hub,
    resolve_or_download_hf_dataset,
};

// Security & resource bounds enforced at HTTP boundaries.
const DEFAULT_MAX_SESSIONS: usize = 2;
const MAX_SNAPSHOTS_PER_SESSION: usize = 16;
const MAX_PATH_BYTES: usize = 512;
const MAX_NAME_BYTES: usize = 64;
const MAX_BATCH_EXAMPLES: usize = 64;
const MAX_SEQ_LEN: usize = 8192;
const MAX_PROMPTS_PER_SAMPLE: usize = 32;
const MAX_SAMPLES_PER_PROMPT: usize = 32;
const MAX_TOTAL_SAMPLES: usize = 128;
const MAX_NEW_TOKENS_CAP: usize = 2048;
const MAX_TEXT_BYTES: usize = 256 * 1024;
const MAX_INLINE_DATA_BYTES: usize = 8 * 1024 * 1024;
const MAX_STOP_TOKENS: usize = 32;
const ACTOR_QUEUE_CAPACITY: usize = 64;
const EVENT_CHANNEL_CAPACITY: usize = 256;

/// Configuration governing interactive training sessions on `tensa-server`.
#[derive(Debug, Clone)]
pub struct TrainManagerConfig {
    /// Maximum number of concurrently resident GPU training sessions (defaults to `2`).
    pub max_sessions: usize,
    /// Optional root directory restricting `save_state`, `load_state`, and `export` paths.
    /// When `Some`, every output/checkpoint path must resolve inside this directory.
    pub allowed_output_root: Option<PathBuf>,
    /// Optional list of allowed model root directories for `POST /v1/train/sessions`.
    /// When empty, any local directory without `..` / NUL is accepted.
    pub allowed_model_roots: Vec<PathBuf>,
}

impl Default for TrainManagerConfig {
    fn default() -> Self {
        Self {
            max_sessions: DEFAULT_MAX_SESSIONS,
            allowed_output_root: None,
            allowed_model_roots: Vec::new(),
        }
    }
}

/// Live hot-mounted adapter runtime owned by [`TrainSessionManager`] so Studio Step 4 can mount
/// and chat multi-turn with any freshly trained adapter even when `tensa serve --open` was started
/// without `--lm-model`.
#[derive(Debug, Clone)]
pub(crate) struct MountedAdapterSlot {
    pub(crate) name: String,
    pub(crate) model_dir: String,
    pub(crate) adapter_dir: String,
    pub(crate) quant: String,
    pub(crate) service: crate::causal_lm::CausalLmService,
}

/// Concurrent manager owning active per-session GPU training actors and end-to-end training jobs.
#[derive(Debug, Clone)]
pub struct TrainSessionManager {
    config: Arc<TrainManagerConfig>,
    sessions: Arc<DashMap<String, SessionHandle>>,
    jobs: Arc<DashMap<String, JobHandle>>,
    mounted: Arc<RwLock<Option<MountedAdapterSlot>>>,
    worker_queue: Arc<crate::train_worker::TrainWorkerQueue>,
    /// Atomic capacity semaphore acquired *before* loading weights onto GPU, preventing concurrent
    /// `POST /v1/train/sessions` or `POST /v1/train/jobs` races from oversubscribing GPU VRAM.
    session_slots: Arc<Semaphore>,
}

impl Default for TrainSessionManager {
    fn default() -> Self {
        Self::new(TrainManagerConfig::default())
    }
}

impl TrainSessionManager {
    /// Creates a new training session manager with explicit security and concurrency limits.
    #[must_use]
    pub fn new(config: TrainManagerConfig) -> Self {
        let cap = config.max_sessions.max(1);
        Self {
            config: Arc::new(config),
            sessions: Arc::new(DashMap::new()),
            jobs: Arc::new(DashMap::new()),
            mounted: Arc::new(RwLock::new(None)),
            worker_queue: Arc::new(crate::train_worker::TrainWorkerQueue::default()),
            session_slots: Arc::new(Semaphore::new(cap)),
        }
    }

    /// Returns the number of currently active GPU training sessions.
    #[must_use]
    pub fn active_session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Returns a cloned snapshot of the currently hot-mounted LoRA adapter slot, if any.
    #[must_use]
    pub(crate) fn mounted_slot(&self) -> Option<MountedAdapterSlot> {
        self.mounted.read().ok().and_then(|g| g.clone())
    }

    /// Returns the model path associated with an active training session.
    #[must_use]
    pub fn session_model_path(&self, id: &str) -> Option<String> {
        self.sessions.get(id).map(|e| e.value().model_path.clone())
    }

    /// Returns the shared pull-based single-GPU worker queue.
    #[must_use]
    pub fn worker_queue(&self) -> Arc<crate::train_worker::TrainWorkerQueue> {
        Arc::clone(&self.worker_queue)
    }

    /// Returns the active security & concurrency configuration for training endpoints.
    #[must_use]
    pub fn config(&self) -> &TrainManagerConfig {
        &self.config
    }

    /// Attempts to acquire one single-GPU training concurrency permit without blocking.
    pub(crate) fn try_acquire_slot(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        Arc::clone(&self.session_slots).try_acquire_owned().ok()
    }

    /// Closes all active training sessions and cancels any running jobs cleanly.
    pub async fn shutdown_all(&self) {
        if let Ok(mut g) = self.mounted.write() {
            *g = None;
        }
        for entry in self.jobs.iter() {
            entry.value().cancel.store(true, Ordering::Release);
            entry.value().pause_ctrl.cancel_and_wake();
        }
        let keys: Vec<String> = self.sessions.iter().map(|e| e.key().clone()).collect();
        for id in keys {
            if let Some((_, handle)) = self.sessions.remove(&id) {
                handle.shutdown().await;
            }
        }
    }
}

#[derive(Debug, Default)]
struct PauseState {
    paused: bool,
    cancelled: bool,
}

/// Zero-polling, deadlock-free pause/resume coordinator shared between HTTP handlers and blocking
/// single-GPU training worker threads (`clade:DES-559` §2, `clade:PLAN-130` Phase 2.4).
#[derive(Debug, Default)]
pub(crate) struct PauseControl {
    paused_fast: AtomicBool,
    state: Mutex<PauseState>,
    cv: Condvar,
}

impl PauseControl {
    /// Marks the job paused so the worker blocks at the next step boundary, yielding GPU compute.
    pub(crate) fn pause(&self) {
        if let Ok(mut st) = self.state.lock()
            && !st.cancelled
        {
            st.paused = true;
            self.paused_fast.store(true, Ordering::Release);
        }
    }

    /// Resumes a paused job immediately (<1ms latency via `Condvar::notify_all`).
    pub(crate) fn resume(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.paused = false;
            self.paused_fast.store(false, Ordering::Release);
            self.cv.notify_all();
        }
    }

    /// Atomically cancels and wakes any worker blocked in [`Self::wait_if_paused`], guaranteeing
    /// zero deadlock on cancel or server shutdown.
    pub(crate) fn cancel_and_wake(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.cancelled = true;
            st.paused = false;
            self.paused_fast.store(false, Ordering::Release);
            self.cv.notify_all();
        }
    }

    /// Fast-path step-boundary check: zero mutex overhead when not paused. When paused, blocks
    /// until resumed or cancelled, returning `true` iff cancellation was requested.
    pub(crate) fn wait_if_paused(&self, cancel: &AtomicBool) -> bool {
        if !self.paused_fast.load(Ordering::Acquire) {
            return cancel.load(Ordering::Acquire);
        }
        let Ok(mut st) = self.state.lock() else {
            return true;
        };
        while st.paused && !st.cancelled && !cancel.load(Ordering::Acquire) {
            match self.cv.wait(st) {
                Ok(next) => st = next,
                Err(_) => return true,
            }
        }
        st.cancelled || cancel.load(Ordering::Acquire)
    }
}

#[derive(Debug, Clone)]
struct JobHandle {
    state: Arc<RwLock<TrainJobInfo>>,
    cancel: Arc<AtomicBool>,
    pause_ctrl: Arc<PauseControl>,
    events: broadcast::Sender<TrainJobEvent>,
}

/// Live and terminal state of an end-to-end single-GPU training job (`POST /v1/train/jobs`).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainJobInfo {
    /// Unique job identifier.
    pub job_id: String,
    /// Lifecycle status (`"running"`, `"paused"`, `"completed"`, `"cancelled"`, `"failed"`).
    pub status: String,
    /// Fine-grained execution phase (`"loading_model"`, `"tokenizing"`, `"training"`,
    /// `"evaluating"`, `"completed"`, `"cancelled"`, `"failed"`).
    pub phase: String,
    /// Human-readable status detail for the current phase (shown in Studio progress banner).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase_detail: Option<String>,
    /// Base model path.
    pub model: String,
    /// Output adapter directory.
    pub out_dir: String,
    /// Auto-selected or requested quantization mode.
    pub quant: String,
    /// Active LoRA rank `r`.
    pub rank: usize,
    /// Planned epochs.
    pub epochs: usize,
    /// Current 1-based epoch.
    pub current_epoch: usize,
    /// Completed optimizer steps.
    pub step: u64,
    /// Planned total optimizer steps.
    pub total_steps: usize,
    /// Fractional progress (`0.0..=1.0`).
    pub progress: f64,
    /// Latest training NLL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_nll: Option<f64>,
    /// Latest held-out validation NLL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_nll: Option<f64>,
    /// Best held-out validation NLL seen so far.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_val_nll: Option<f64>,
    /// Latest measured training throughput in tokens/sec.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
    /// Elapsed wall-clock seconds since job launch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_secs: Option<f64>,
    /// Estimated remaining wall-clock seconds (when progress > 0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta_secs: Option<f64>,
    /// Auto-config rationale summary.
    pub rationale: String,
    /// Unix epoch seconds when the job started.
    pub created_at_unix_s: u64,
    /// Final report (including Before vs After comparisons) once completed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report: Option<SftJobReport>,
    /// Error message when `status == "failed"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Request body for `POST /v1/train/jobs` (one-click end-to-end SFT with Auto-Config).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StartTrainJobRequest {
    /// Local Causal LM checkpoint directory.
    pub model: String,
    /// Output directory for exported PEFT adapter and `eval_report.json`.
    pub out_dir: String,
    /// Local path to a dataset file (`.jsonl`, `.csv`, `.tsv`, `.md`, `.txt`) or docs directory.
    pub data_path: Option<String>,
    /// Optional explicit held-out evaluation dataset path or `hf:owner/repo[:split]` (replaces
    /// automatic 90/10 validation split when provided).
    pub eval_data_path: Option<String>,
    /// Inline dataset content uploaded directly from Studio (up to 8 MiB).
    pub inline_data: Option<String>,
    /// Format hint for `inline_data` (`"jsonl"`, `"csv"`, `"tsv"`, `"md"`, defaults to `"jsonl"`).
    pub inline_format: Option<String>,
    /// Optional quantization override (`"bf16"`, `"q8"`, `"q4"`; auto-selected when omitted).
    pub quant: Option<String>,
    /// Optional LoRA rank override (`1..=1024`; auto-selected when omitted).
    pub rank: Option<usize>,
    /// Optional epochs override (`1..=100`; auto-selected when omitted).
    pub epochs: Option<usize>,
    /// Optional peak learning rate override (`auto` when omitted).
    pub lr: Option<f32>,
    /// Optional max sequence length override (`16..=8192`; defaults to `512`).
    pub max_seq_len: Option<usize>,
    /// Optional GRPO reward verifier spec (`exact`, `contains`, `json`, `json-keys:...`,
    /// `regex:...`; defaults to `"exact"` when GRPO dataset is detected).
    pub reward: Option<String>,
    /// Optional LoRA target modules (`"all"`, `"attn"`, `"mlp"`, or comma-separated names).
    pub targets: Option<String>,
    /// Optional NEFTune uniform embedding noise `alpha` (`0.0` disables; e.g. `5.0`).
    pub neftune_alpha: Option<f32>,
    /// Optional existing PEFT LoRA adapter directory to warm-start from (multi-stage
    /// continuation).
    pub init_adapter: Option<String>,
    /// Optional system prompt prepended consistently across training, evaluation, and inference.
    pub system_prompt: Option<String>,
    /// Number of held-out prompts to compare Before vs After (`0..=8`; defaults to `3`).
    pub compare_samples: Option<usize>,
    /// Deterministic PRNG seed.
    pub seed: Option<u64>,
    /// Unified local execution method (`auto`, `sft_lora`, `dpo`, `simpo`, `orpo`, `kto`, `grpo`,
    /// `full_ft`, `full_qat`, `distill`). Defaults to `"auto"` (dataset-driven QLoRA).
    pub method: Option<String>,
    /// Group-STE QAT bit width (`4` or `8`) when `method == "full_qat"`.
    pub qat_bits: Option<u32>,
    /// Optional online teacher model preset/path/repo when `method == "distill"`.
    pub teacher_model: Option<String>,
    /// Optional offline precomputed Top-K teacher cache JSONL path when `method == "distill"`.
    pub teacher_cache: Option<String>,
    /// Export bit-exact MLX-affine quantized Safetensors when `method == "full_qat"`.
    pub export_quantized: Option<bool>,
    /// Enable FP8 E4M3 delayed-scaling mixed precision for Full-FT/QAT/Distill.
    pub fp8: Option<bool>,
    /// Enable zero-cross-document-leakage BFD Varlen sequence packing.
    pub varlen_packing: Option<bool>,
    /// ASR encoder submodule policy (`freeze`, `lora`, `full`, `qat`) when `method == "asr"`.
    pub encoder_policy: Option<String>,
    /// ASR projector submodule policy (`freeze`, `lora`, `full`, `qat`) when `method == "asr"`.
    pub projector_policy: Option<String>,
    /// ASR LLM submodule policy (`freeze`, `lora`, `full`, `qat`) when `method == "asr"`.
    pub llm_policy: Option<String>,
    /// ASR KL anchor regularization coefficient when `method == "asr"`.
    pub kl_coef: Option<f32>,
    /// Truncated transformer layer count when `method == "reranker"`.
    pub num_layers: Option<usize>,
    /// Teacher KL distillation weight when `method == "reranker"`.
    pub teacher_kl_weight: Option<f32>,
    /// Base score mixing weight when `method == "reranker"`.
    pub base_score_weight: Option<f32>,
}

#[derive(Debug, Clone)]
struct SessionHandle {
    tx: mpsc::Sender<TrainCommand>,
    events: broadcast::Sender<TrainEvent>,
    model_path: String,
    _slot_permit: Arc<OwnedSemaphorePermit>,
}

impl SessionHandle {
    async fn call<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<Result<T, TrainApiError>>) -> TrainCommand,
    ) -> Result<T, TrainApiError> {
        let (resp_tx, resp_rx) = oneshot::channel();
        self.tx
            .send(build(resp_tx))
            .await
            .map_err(|_| TrainApiError::gone("training session worker is no longer running"))?;
        resp_rx
            .await
            .map_err(|_| TrainApiError::gone("training session worker terminated unexpectedly"))?
    }

    async fn shutdown(&self) {
        let (tx, rx) = oneshot::channel();
        if self
            .tx
            .send(TrainCommand::Shutdown { reply: tx })
            .await
            .is_ok()
        {
            let _ = rx.await;
        }
    }
}

/// Structured SSE telemetry event emitted by a training session.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainEvent {
    /// Session identifier.
    pub session_id: String,
    /// Event kind (`session_created`, `forward`, `forward_backward`, `optim_step`, `sample`,
    /// `snapshot`, `restore`, `save_state`, `load_state`, `export`, `session_closed`).
    pub kind: &'static str,
    /// Current optimizer step when the event was recorded.
    pub step: u64,
    /// Unix epoch milliseconds.
    pub timestamp_ms: u64,
    /// Event-specific summary metrics.
    pub data: serde_json::Value,
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[derive(Debug)]
pub(crate) struct TrainApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl TrainApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "invalid_argument",
            message: msg.into(),
        }
    }

    fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            code: "not_found",
            message: msg.into(),
        }
    }

    fn conflict(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            code,
            message: msg.into(),
        }
    }

    fn capacity(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: "session_capacity_exceeded",
            message: msg.into(),
        }
    }

    fn gone(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::GONE,
            code: "session_closed",
            message: msg.into(),
        }
    }

    fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "train_error",
            message: msg.into(),
        }
    }

    pub(crate) fn into_response(self) -> Response {
        api_error(self.status, self.code, self.message)
    }
}

impl From<tensa_lm_train::LmTrainError> for TrainApiError {
    fn from(err: tensa_lm_train::LmTrainError) -> Self {
        match err {
            tensa_lm_train::LmTrainError::InvalidInput(msg)
            | tensa_lm_train::LmTrainError::Config(msg) => Self::bad_request(msg),
            other => Self::internal(other.to_string()),
        }
    }
}

// ---------------------------------------------------------------------------
// Public HTTP Request / Response DTOs (strict camelCase + deny_unknown_fields)
// ---------------------------------------------------------------------------

/// `POST /v1/train/sessions` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateSessionRequest {
    /// Local Causal LM checkpoint directory or cached preset (`deepseek-r1-1.5b`, `qwen2.5-0.5b`,
    /// `qwen3-0.6b`, `qwen3-1.7b`, `llama3-1b`, or `owner/repo`).
    pub model: String,
    /// Base quantization mode (`bf16`, `q8`, or `q4`; defaults to `q4`).
    #[serde(default = "default_quant")]
    pub quant: String,
    /// Quantization group size (`32`, `64`, or `128`; defaults to `64`).
    #[serde(default = "default_group_size")]
    pub group_size: u32,
    /// LoRA rank `r` (`1..=1024`; defaults to `16`).
    #[serde(default = "default_rank")]
    pub rank: usize,
    /// LoRA scaling alpha (defaults to `2 * rank`).
    pub alpha: Option<f32>,
    /// Optional subset of LoRA targets (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
    /// `up_proj`, `down_proj`). Defaults to all 7 projections.
    #[serde(default)]
    pub targets: Vec<LoraTarget>,
    /// Optional inclusive-exclusive layer range `[start, end)`.
    pub layer_range: Option<(usize, usize)>,
    /// AdamW decoupled weight decay (defaults to `0.01`).
    #[serde(default = "default_weight_decay")]
    pub weight_decay: f32,
    /// Global gradient L2 clip norm (defaults to `1.0`; `<= 0` disables clipping).
    #[serde(default = "default_grad_clip")]
    pub grad_clip_norm: f32,
    /// LoRA+ B-matrix learning rate ratio (defaults to `1.0`).
    #[serde(default = "default_lora_plus")]
    pub lora_plus: f32,
    /// Enable 8-bit block-quantized AdamW (defaults to `false`).
    #[serde(default)]
    pub optim_8bit: bool,
    /// Deterministic PRNG seed (defaults to `42`).
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Optional path to an existing atomic `save_state` directory to restore immediately.
    pub resume_dir: Option<String>,
}

fn default_quant() -> String {
    "q4".to_owned()
}
const fn default_group_size() -> u32 {
    64
}
const fn default_rank() -> usize {
    16
}
const fn default_weight_decay() -> f32 {
    0.01
}
const fn default_grad_clip() -> f32 {
    1.0
}
const fn default_lora_plus() -> f32 {
    1.0
}
const fn default_seed() -> u64 {
    42
}
const fn default_one() -> usize {
    1
}
const fn default_max_new_tokens() -> usize {
    64
}
const fn default_temperature() -> f32 {
    1.0
}
const fn default_top_p() -> f32 {
    1.0
}
fn default_weights_selector() -> String {
    "current".to_owned()
}
const fn default_true() -> bool {
    true
}

/// Summary metadata describing an active training session.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionInfoResponse {
    /// Unique session identifier.
    pub session_id: String,
    /// Resolved model directory path.
    pub model_path: String,
    /// Model architecture type (`qwen2`, `qwen3`, `llama`, `mistral`).
    pub model_type: String,
    /// Device name running this training actor.
    pub device: String,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Hidden dimension `D`.
    pub hidden_size: usize,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Total trainable FP32 LoRA parameters.
    pub trainable_params: usize,
    /// Base model GPU memory in bytes.
    pub base_memory_bytes: usize,
    /// Additional trainer GPU memory in bytes (LoRA + optimizer + checkpoints + 1 MiB CCE).
    pub trainer_memory_bytes: usize,
    /// Completed optimizer step count.
    pub step: u64,
    /// Number of forward/backward micro-batches accumulated since the last `zero_grad` /
    /// `optim_step`.
    pub accumulated_micro_batches: usize,
    /// Most recent sequential `seq` idempotency token processed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_seq: Option<u64>,
    /// Named in-memory adapter snapshots held by this session.
    pub snapshots: Vec<String>,
    /// Session creation Unix timestamp in seconds.
    pub created_at_unix_s: u64,
}

/// One training or evaluation sequence supplied via token IDs or raw `(prompt, completion)` text.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SequenceInput {
    /// Pre-tokenized input sequence `[S]`. Must be paired with `targets`.
    pub input_ids: Option<Vec<u32>>,
    /// Per-position next-token targets `[S]` (`-100` masks ignored/prompt positions).
    pub targets: Option<Vec<i32>>,
    /// Raw prompt text (used when `inputIds` is omitted).
    pub prompt: Option<String>,
    /// Raw completion text (paired with `prompt`).
    pub completion: Option<String>,
    /// Optional truncation cap for text tokenization (defaults to `2048`, max `8192`).
    pub max_seq_len: Option<usize>,
}

/// `POST /v1/train/sessions/{id}/forward` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ForwardRequest {
    /// Batch of sequences to evaluate (`1..=64`).
    pub examples: Vec<SequenceInput>,
    /// Which adapter weights to evaluate: `"current"` (default), `"base"` (frozen reference
    /// policy with zero extra VRAM), or `"snapshot:<name>"`.
    #[serde(default = "default_weights_selector")]
    pub weights: String,
}

/// Per-sequence output returned by `/forward`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ForwardExampleResult {
    /// Per-position target log-probabilities (`0.0` at masked positions).
    pub logprobs: Vec<f32>,
    /// Mean NLL across supervised positions.
    pub mean_nll: f64,
    /// Number of supervised (non-masked) tokens.
    pub supervised_tokens: usize,
}

/// `POST /v1/train/sessions/{id}/forward` response body.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ForwardResponse {
    /// Weights selector actually evaluated.
    pub weights: String,
    /// Per-example log-probability results.
    pub results: Vec<ForwardExampleResult>,
    /// Aggregate token-weighted mean NLL across all examples.
    pub mean_nll: f64,
    /// Aggregate supervised tokens across all examples.
    pub supervised_tokens: usize,
}

/// Loss objective for `POST /v1/train/sessions/{id}/forward_backward`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ForwardBackwardLoss {
    /// Standard supervised cross-entropy (`-weight * sum log p(y_t)`). When `lossWeight` is
    /// omitted, defaults to `1.0 / total_supervised_tokens`.
    CrossEntropy {
        /// Optional scalar weight multiplied into every supervised token's loss.
        #[serde(rename = "lossWeight")]
        loss_weight: Option<f32>,
    },
    /// Arbitrary linear per-token surrogate `sum_t coeffs[i][t] * log p(y_{i,t})` where `coeffs`
    /// are exact analytical derivatives `\partial L / \partial \log \pi_\theta(y_{i,t})` (drives
    /// external GRPO / RLOO / DPO / GKD / SDFT / multi-turn agent RL).
    Linear {
        /// Per-example per-position coefficient vectors matching each example's sequence length.
        coeffs: Vec<Vec<f32>>,
    },
}

impl Default for ForwardBackwardLoss {
    fn default() -> Self {
        Self::CrossEntropy { loss_weight: None }
    }
}

/// `POST /v1/train/sessions/{id}/forward_backward` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ForwardBackwardRequest {
    /// Batch of sequences to pack and differentiate (`1..=64`).
    pub examples: Vec<SequenceInput>,
    /// Loss specification (`cross_entropy` or `linear`). Defaults to `cross_entropy`.
    #[serde(default)]
    pub loss: ForwardBackwardLoss,
    /// If `true`, zeros accumulated LoRA gradients before running this backward pass.
    #[serde(default)]
    pub zero_grad: bool,
    /// Optional monotonic sequence number for idempotent retries (`seq == last_seq` replays cached
    /// response; `seq < last_seq` returns `409 Conflict`).
    pub seq: Option<u64>,
}

/// Per-example result from `/forward_backward`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ForwardBackwardExampleResult {
    /// Sum of per-token losses from Apple CCE.
    pub total_loss: f64,
    /// Mean NLL across supervised tokens.
    pub mean_nll: f64,
    /// Number of supervised tokens in this example.
    pub supervised_tokens: usize,
    /// Per-position target log-probabilities from the forward pass.
    pub logprobs: Vec<f32>,
}

/// `POST /v1/train/sessions/{id}/forward_backward` response body.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ForwardBackwardResponse {
    /// Per-example losses and log-probabilities.
    pub results: Vec<ForwardBackwardExampleResult>,
    /// Sum of `total_loss` across all examples in this call.
    pub total_loss: f64,
    /// Token-weighted mean NLL across all examples in this call.
    pub mean_nll: f64,
    /// Total supervised tokens in this call.
    pub supervised_tokens: usize,
    /// Total micro-batches accumulated since the last `zero_grad` / `optim_step`.
    pub accumulated_micro_batches: usize,
    /// Whether this response was served from the idempotency cache.
    pub replayed: bool,
}

/// `POST /v1/train/sessions/{id}/optim_step` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OptimStepRequest {
    /// Learning rate applied to LoRA `A` matrices (`B` receives `lr * lora_plus`).
    pub lr: f32,
    /// Optional monotonic sequence number for idempotent retries.
    pub seq: Option<u64>,
}

/// `POST /v1/train/sessions/{id}/optim_step` response body.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OptimStepResponse {
    /// Completed optimizer step count after this update.
    pub step: u64,
    /// Learning rate applied.
    pub lr: f32,
    /// Global pre-clip L2 gradient norm.
    pub grad_norm: f32,
    /// Applied gradient clipping factor (`<= 1.0`).
    pub grad_scale: f32,
    /// Whether this response was served from the idempotency cache.
    pub replayed: bool,
}

/// Prompt input for `POST /v1/train/sessions/{id}/sample`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PromptInput {
    /// Pre-tokenized prompt IDs.
    pub prompt_ids: Option<Vec<u32>>,
    /// Raw prompt text tokenized by the session model's tokenizer.
    pub prompt: Option<String>,
}

/// `POST /v1/train/sessions/{id}/sample` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SampleRequest {
    /// Prompts to sample completions from (`1..=32`).
    pub prompts: Vec<PromptInput>,
    /// Number of sampled completions per prompt (`1..=32`, total `prompts.len() * n <= 128`).
    #[serde(default = "default_one")]
    pub n: usize,
    /// Maximum newly generated tokens per completion (`1..=2048`).
    #[serde(default = "default_max_new_tokens")]
    pub max_new_tokens: usize,
    /// Softmax sampling temperature (`0.0` = greedy argmax, `1.0` = unwarped policy).
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// Optional top-k truncation (`0` disables top-k).
    #[serde(default)]
    pub top_k: usize,
    /// Nucleus top-p cutoff (`1.0` disables top-p).
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    /// Optional explicit stop token IDs (defaults to the model's EOS token IDs).
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    /// Optional explicit PRNG seed override for this call.
    pub seed: Option<u64>,
    /// Weights selector (`"current"`, `"base"`, or `"snapshot:<name>"`).
    #[serde(default = "default_weights_selector")]
    pub weights: String,
    /// Whether to include UTF-8 decoded completion text alongside exact token IDs (default
    /// `true`).
    #[serde(default = "default_true")]
    pub decode: bool,
}

/// One sampled completion returned by `/sample`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SampledCompletion {
    /// Index into the request's `prompts` array.
    pub prompt_index: usize,
    /// Exact prompt token IDs fed to the sampler.
    pub prompt_ids: Vec<u32>,
    /// Newly generated completion token IDs.
    pub completion_ids: Vec<u32>,
    /// Exact per-token `log pi_sample(y_t | x, y_<t)` recorded during generation.
    pub sampling_logprobs: Vec<f32>,
    /// Exact per-token Shannon entropy in nats.
    pub entropies: Vec<f32>,
    /// Whether generation terminated on a stop/EOS token.
    pub finished_eos: bool,
    /// Optional decoded completion text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// `POST /v1/train/sessions/{id}/sample` response body.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SampleResponse {
    /// Weights selector actually sampled.
    pub weights: String,
    /// Sampled trajectories with exact token IDs, log-probabilities, and entropies.
    pub completions: Vec<SampledCompletion>,
}

/// `POST /v1/train/sessions/{id}/snapshot` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SnapshotRequest {
    /// Snapshot identifier (`^[a-zA-Z0-9_-]{1,64}$`).
    pub name: String,
}

/// `POST /v1/train/sessions/{id}/snapshot` response body.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotResponse {
    /// Snapshot identifier stored in host RAM.
    pub name: String,
    /// Optimizer step at snapshot capture time.
    pub step: u64,
    /// Total named snapshots currently held by this session.
    pub snapshot_count: usize,
}

/// `POST /v1/train/sessions/{id}/restore` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RestoreSnapshotRequest {
    /// Snapshot identifier to restore into active LoRA weights.
    pub name: String,
}

/// `POST /v1/train/sessions/{id}/save_state` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SaveStateRequest {
    /// Target directory for atomic full-state checkpoint (`trainer_state.safetensors` +
    /// `state_meta.json`).
    pub out_dir: String,
    /// Optional epoch number persisted in metadata.
    #[serde(default)]
    pub epoch: usize,
    /// Optional dataset cursor persisted in metadata.
    #[serde(default)]
    pub data_cursor: usize,
}

/// `POST /v1/train/sessions/{id}/save_state` response body.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveStateResponse {
    /// Written directory path.
    pub out_dir: String,
    /// Optimizer step saved.
    pub step: u64,
    /// Epoch saved.
    pub epoch: usize,
    /// Data cursor saved.
    pub data_cursor: usize,
    /// BLAKE3 checksum of `trainer_state.safetensors`.
    pub state_blake3: String,
}

/// `POST /v1/train/sessions/{id}/load_state` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LoadStateRequest {
    /// Checkpoint directory previously created by `save_state`.
    pub checkpoint_dir: String,
}

/// `POST /v1/train/sessions/{id}/export` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExportPeftRequest {
    /// Target directory for exported HuggingFace PEFT adapter (`adapter_model.safetensors`,
    /// `adapter_config.json`, `manifest.json`).
    pub out_dir: String,
    /// Optional prompt/dataset digest embedded into `manifest.json`.
    pub prompt_digest: Option<String>,
}

/// `POST /v1/train/sessions/{id}/export` response body.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportPeftResponse {
    /// Written PEFT adapter directory path.
    pub out_dir: String,
    /// Optimizer step at export time.
    pub step: u64,
    /// Trainable parameter count of the exported adapter.
    pub trainable_params: usize,
}

// ---------------------------------------------------------------------------
// Boundary validation helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum WeightSelector {
    Current,
    Base,
    Snapshot(String),
}

fn parse_weight_selector(raw: &str) -> Result<WeightSelector, TrainApiError> {
    let s = raw.trim();
    if s == "current" {
        Ok(WeightSelector::Current)
    } else if s == "base" {
        Ok(WeightSelector::Base)
    } else if let Some(name) = s.strip_prefix("snapshot:") {
        validate_identifier(name, "snapshot name")?;
        Ok(WeightSelector::Snapshot(name.to_owned()))
    } else {
        Err(TrainApiError::bad_request(format!(
            "invalid weights `{s}`: expected `current`, `base`, or `snapshot:<name>`"
        )))
    }
}

fn validate_identifier(raw: &str, label: &str) -> Result<(), TrainApiError> {
    if raw.is_empty() || raw.len() > MAX_NAME_BYTES {
        return Err(TrainApiError::bad_request(format!(
            "{label} must be 1..={MAX_NAME_BYTES} bytes"
        )));
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(TrainApiError::bad_request(format!(
            "{label} `{raw}` must match ^[a-zA-Z0-9_-]{{1,64}}$"
        )));
    }
    Ok(())
}

fn parse_quant_mode(raw: &str, group_size: u32) -> Result<BaseQuantMode, TrainApiError> {
    if !matches!(group_size, 32 | 64 | 128) {
        return Err(TrainApiError::bad_request(format!(
            "groupSize must be 32, 64, or 128, got {group_size}"
        )));
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" => Ok(BaseQuantMode::Bf16),
        "q8" => Ok(BaseQuantMode::Q8 { group_size }),
        "q4" => Ok(BaseQuantMode::Q4 { group_size }),
        "dynamic_q4" | "dq4" => Ok(BaseQuantMode::DynamicQ4 { group_size }),
        other => Err(TrainApiError::bad_request(format!(
            "invalid quant `{other}`: expected `bf16`, `q8`, `q4`, or `dynamic_q4`"
        ))),
    }
}

fn validate_raw_path_str(raw: &str, field: &str) -> Result<PathBuf, TrainApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_PATH_BYTES {
        return Err(TrainApiError::bad_request(format!(
            "{field} must be 1..={MAX_PATH_BYTES} bytes"
        )));
    }
    if trimmed.bytes().any(|b| b == 0) {
        return Err(TrainApiError::bad_request(format!(
            "{field} must not contain NUL bytes"
        )));
    }
    let path = PathBuf::from(trimmed);
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(TrainApiError::bad_request(format!(
                "{field} must not contain `..` path traversal components"
            )));
        }
    }
    Ok(path)
}

fn preset_repo_id(raw: &str) -> Option<&str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "deepseek-r1-1.5b" | "r1-1.5b" => Some("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
        "qwen2.5-0.5b" => Some("Qwen/Qwen2.5-0.5B-Instruct"),
        "qwen3-0.6b" => Some("Qwen/Qwen3-0.6B"),
        "qwen3-1.7b" => Some("Qwen/Qwen3-1.7B"),
        "llama3-1b" => Some("meta-llama/Llama-3.2-1B-Instruct"),
        "gemma-2-2b" => Some("google/gemma-2-2b-it"),
        "gemma-3-1b" => Some("google/gemma-3-1b-it"),
        "gemma-3-4b" => Some("google/gemma-3-4b-it"),
        other if other.contains('/') => Some(raw.trim()),
        _ => None,
    }
}

#[allow(clippy::disallowed_methods)]
pub(crate) async fn resolve_model_path_async(
    raw: &str,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, TrainApiError> {
    let direct = validate_raw_path_str(raw, "model")?;
    let candidate = if direct.is_dir() && direct.join("config.json").is_file() {
        direct
    } else {
        let repo_id = preset_repo_id(raw).ok_or_else(|| {
            TrainApiError::bad_request(format!(
                "model `{raw}` is neither an existing checkpoint directory nor a known preset \
                 (qwen3-1.7b, qwen3-0.6b, deepseek-r1-1.5b, qwen2.5-0.5b, llama3-1b, gemma-2-2b, \
                 gemma-3-1b, gemma-3-4b, or owner/repo)"
            ))
        })?;
        if let Some(cached) = find_cached_hf_snapshot(repo_id) {
            cached
        } else if !allowed_roots.is_empty() {
            return Err(TrainApiError::not_found(format!(
                "cached model `{repo_id}` not found locally (auto-download disabled when \
                 allowed_model_roots is restricted)"
            )));
        } else {
            let hub_root = default_hf_models_cache_root();
            let opts = HfDatasetPullOptions::from_env();
            download_hf_model_snapshot(repo_id, &hub_root, &opts)
                .await
                .map_err(|e| {
                    TrainApiError::not_found(format!(
                        "failed to auto-download HuggingFace model `{repo_id}`: {e}"
                    ))
                })?
        }
    };

    let canonical = std::fs::canonicalize(&candidate).map_err(|e| {
        TrainApiError::bad_request(format!(
            "failed to canonicalize model path `{}`: {e}",
            candidate.display()
        ))
    })?;

    if !allowed_roots.is_empty() {
        let mut permitted = false;
        for root in allowed_roots {
            if let Ok(canon_root) = std::fs::canonicalize(root)
                && canonical.starts_with(&canon_root)
            {
                permitted = true;
                break;
            }
        }
        if !permitted {
            return Err(TrainApiError::bad_request(
                "model path is outside allowed model roots",
            ));
        }
    }
    Ok(canonical)
}

#[allow(clippy::disallowed_methods)]
fn resolve_output_dir(
    raw: &str,
    field: &str,
    allowed_root: Option<&FsPath>,
    must_exist: bool,
) -> Result<PathBuf, TrainApiError> {
    let path = validate_raw_path_str(raw, field)?;
    let resolved = if let Some(root) = allowed_root {
        let canon_root = std::fs::canonicalize(root).map_err(|e| {
            TrainApiError::internal(format!(
                "allowed_output_root `{}` is inaccessible: {e}",
                root.display()
            ))
        })?;
        let candidate = if path.is_absolute() {
            path
        } else {
            canon_root.join(path)
        };
        if must_exist {
            let canon = std::fs::canonicalize(&candidate).map_err(|e| {
                TrainApiError::not_found(format!(
                    "{field} `{}` does not exist: {e}",
                    candidate.display()
                ))
            })?;
            if !canon.starts_with(&canon_root) {
                return Err(TrainApiError::bad_request(format!(
                    "{field} escapes allowed output root"
                )));
            }
            canon
        } else {
            // Walk up to the nearest existing ancestor and verify it stays inside `canon_root`.
            let mut ancestor = candidate.as_path();
            while !ancestor.exists() {
                ancestor = ancestor.parent().ok_or_else(|| {
                    TrainApiError::bad_request(format!("{field} has no valid existing parent"))
                })?;
            }
            let canon_ancestor = std::fs::canonicalize(ancestor).map_err(|e| {
                TrainApiError::bad_request(format!("failed to canonicalize parent: {e}"))
            })?;
            if !canon_ancestor.starts_with(&canon_root) {
                return Err(TrainApiError::bad_request(format!(
                    "{field} escapes allowed output root"
                )));
            }
            let rel = candidate.strip_prefix(ancestor).map_err(|_| {
                TrainApiError::bad_request(format!("{field} escapes allowed output root"))
            })?;
            let joined = canon_ancestor.join(rel);
            if !joined.starts_with(&canon_root) {
                return Err(TrainApiError::bad_request(format!(
                    "{field} escapes allowed output root"
                )));
            }
            joined
        }
    } else if must_exist {
        std::fs::canonicalize(&path).map_err(|e| {
            TrainApiError::not_found(format!("{field} `{}` does not exist: {e}", path.display()))
        })?
    } else {
        path
    };
    Ok(resolved)
}

fn materialize_example<B: Backend>(
    model: &CausalLmModel<B>,
    input: &SequenceInput,
) -> Result<CausalExample, TrainApiError> {
    let eos = model.config().eos_token_ids.first().copied();
    match (
        &input.input_ids,
        &input.targets,
        &input.prompt,
        &input.completion,
    ) {
        (Some(ids), Some(tgts), None, None) => {
            if ids.is_empty() || ids.len() > MAX_SEQ_LEN {
                return Err(TrainApiError::bad_request(format!(
                    "inputIds length must be in 1..={MAX_SEQ_LEN}, got {}",
                    ids.len()
                )));
            }
            if ids.len() != tgts.len() {
                return Err(TrainApiError::bad_request(format!(
                    "inputIds len ({}) != targets len ({})",
                    ids.len(),
                    tgts.len()
                )));
            }
            let vocab = model.config().vocab_size;
            for &id in ids {
                if (id as usize) >= vocab {
                    return Err(TrainApiError::bad_request(format!(
                        "input token id {id} >= vocab_size ({vocab})"
                    )));
                }
            }
            let mut u32_targets = Vec::with_capacity(tgts.len());
            for &t in tgts {
                if t < 0 {
                    u32_targets.push(CCE_IGNORE_INDEX);
                } else {
                    let t_u32 = u32::try_from(t).map_err(|_| {
                        TrainApiError::bad_request(format!("invalid target token id {t}"))
                    })?;
                    if (t_u32 as usize) >= vocab {
                        return Err(TrainApiError::bad_request(format!(
                            "target token id {t_u32} >= vocab_size ({vocab})"
                        )));
                    }
                    u32_targets.push(t_u32);
                }
            }
            Ok(CausalExample {
                input_ids: ids.clone(),
                targets: u32_targets,
            })
        }
        (None, None, Some(prompt), Some(completion)) => {
            if prompt.len() > MAX_TEXT_BYTES || completion.len() > MAX_TEXT_BYTES {
                return Err(TrainApiError::bad_request(format!(
                    "prompt and completion must each be <= {MAX_TEXT_BYTES} bytes"
                )));
            }
            let max_len = input.max_seq_len.unwrap_or(2048);
            if !(2..=MAX_SEQ_LEN).contains(&max_len) {
                return Err(TrainApiError::bad_request(format!(
                    "maxSeqLen must be in 2..={MAX_SEQ_LEN}, got {max_len}"
                )));
            }
            let p_enc = model
                .tokenizer()
                .encode(prompt.as_str(), false)
                .map_err(|e| {
                    TrainApiError::bad_request(format!("prompt tokenization error: {e}"))
                })?;
            let c_enc = model
                .tokenizer()
                .encode(completion.as_str(), false)
                .map_err(|e| {
                    TrainApiError::bad_request(format!("completion tokenization error: {e}"))
                })?;
            let mut p_ids: Vec<u32> = p_enc.get_ids().to_vec();
            let mut c_ids: Vec<u32> = c_enc.get_ids().to_vec();
            if let Some(eos_id) = eos
                && c_ids.last().copied() != Some(eos_id)
            {
                c_ids.push(eos_id);
            }
            if p_ids.is_empty() || c_ids.is_empty() {
                return Err(TrainApiError::bad_request(
                    "tokenized prompt and completion must both be non-empty",
                ));
            }
            // Truncate from prompt head if combined length exceeds max_len while keeping >= 1
            // prompt token and >= 1 completion token.
            if p_ids.len() + c_ids.len() > max_len + 1 {
                let cap = max_len + 1;
                if c_ids.len() >= cap {
                    c_ids.truncate(cap - 1);
                    p_ids = vec![p_ids[p_ids.len() - 1]];
                } else {
                    let keep_p = cap - c_ids.len();
                    let drop_n = p_ids.len().saturating_sub(keep_p);
                    p_ids.drain(..drop_n);
                }
            }
            CausalExample::from_prompt_completion(&p_ids, &c_ids, 0).map_err(TrainApiError::from)
        }
        _ => Err(TrainApiError::bad_request(
            "each example must specify either (`inputIds` + `targets`) or (`prompt` + \
             `completion`)",
        )),
    }
}

fn materialize_prompt<B: Backend>(
    model: &CausalLmModel<B>,
    input: &PromptInput,
) -> Result<Vec<u32>, TrainApiError> {
    match (&input.prompt_ids, &input.prompt) {
        (Some(ids), None) => {
            if ids.is_empty() || ids.len() > MAX_SEQ_LEN {
                return Err(TrainApiError::bad_request(format!(
                    "promptIds length must be in 1..={MAX_SEQ_LEN}, got {}",
                    ids.len()
                )));
            }
            let vocab = model.config().vocab_size;
            for &id in ids {
                if (id as usize) >= vocab {
                    return Err(TrainApiError::bad_request(format!(
                        "prompt token id {id} >= vocab_size ({vocab})"
                    )));
                }
            }
            Ok(ids.clone())
        }
        (None, Some(text)) => {
            if text.is_empty() || text.len() > MAX_TEXT_BYTES {
                return Err(TrainApiError::bad_request(format!(
                    "prompt text must be 1..={MAX_TEXT_BYTES} bytes"
                )));
            }
            let enc = model
                .tokenizer()
                .encode(text.as_str(), false)
                .map_err(|e| {
                    TrainApiError::bad_request(format!("prompt tokenization error: {e}"))
                })?;
            let ids = enc.get_ids().to_vec();
            if ids.is_empty() || ids.len() > MAX_SEQ_LEN {
                return Err(TrainApiError::bad_request(format!(
                    "tokenized prompt length must be in 1..={MAX_SEQ_LEN}, got {}",
                    ids.len()
                )));
            }
            Ok(ids)
        }
        _ => Err(TrainApiError::bad_request(
            "each prompt must specify exactly one of `promptIds` or `prompt`",
        )),
    }
}

// ---------------------------------------------------------------------------
// Dedicated GPU Worker Actor
// ---------------------------------------------------------------------------

enum TrainCommand {
    Info {
        reply: oneshot::Sender<Result<SessionInfoResponse, TrainApiError>>,
    },
    Forward {
        req: ForwardRequest,
        reply: oneshot::Sender<Result<ForwardResponse, TrainApiError>>,
    },
    ForwardBackward {
        req: ForwardBackwardRequest,
        reply: oneshot::Sender<Result<ForwardBackwardResponse, TrainApiError>>,
    },
    OptimStep {
        req: OptimStepRequest,
        reply: oneshot::Sender<Result<OptimStepResponse, TrainApiError>>,
    },
    Sample {
        req: SampleRequest,
        reply: oneshot::Sender<Result<SampleResponse, TrainApiError>>,
    },
    Snapshot {
        name: String,
        reply: oneshot::Sender<Result<SnapshotResponse, TrainApiError>>,
    },
    RestoreSnapshot {
        name: String,
        reply: oneshot::Sender<Result<SessionInfoResponse, TrainApiError>>,
    },
    DeleteSnapshot {
        name: String,
        reply: oneshot::Sender<Result<SessionInfoResponse, TrainApiError>>,
    },
    SaveState {
        out_dir: PathBuf,
        epoch: usize,
        data_cursor: usize,
        reply: oneshot::Sender<Result<SaveStateResponse, TrainApiError>>,
    },
    LoadState {
        checkpoint_dir: PathBuf,
        reply: oneshot::Sender<Result<SessionInfoResponse, TrainApiError>>,
    },
    ExportPeft {
        out_dir: PathBuf,
        prompt_digest: String,
        reply: oneshot::Sender<Result<ExportPeftResponse, TrainApiError>>,
    },
    Shutdown {
        reply: oneshot::Sender<()>,
    },
}

enum CachedSeqResponse {
    ForwardBackward(ForwardBackwardResponse),
    OptimStep(OptimStepResponse),
}

struct SessionActorState<B: Backend> {
    session_id: String,
    model_path: String,
    device_name: String,
    created_at_unix_s: u64,
    trainer: CausalLoraTrainer<B>,
    sampler: Option<CausalSampler<B>>,
    snapshots: BTreeMap<String, LoraAdapterSnapshot>,
    rng: SplitMix64,
    accumulated_micro_batches: usize,
    last_seq: Option<u64>,
    last_seq_cache: Option<(u64, CachedSeqResponse)>,
    events: broadcast::Sender<TrainEvent>,
}

impl<B: Backend> SessionActorState<B> {
    fn emit(&self, kind: &'static str, data: serde_json::Value) {
        let _ = self.events.send(TrainEvent {
            session_id: self.session_id.clone(),
            kind,
            step: self.trainer.step(),
            timestamp_ms: now_unix_ms(),
            data,
        });
    }

    fn info(&self) -> SessionInfoResponse {
        let cfg = self.trainer.model().config();
        SessionInfoResponse {
            session_id: self.session_id.clone(),
            model_path: self.model_path.clone(),
            model_type: cfg.model_type.clone(),
            device: self.device_name.clone(),
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            trainable_params: self.trainer.trainable_param_count(),
            base_memory_bytes: self.trainer.model().memory_bytes(),
            trainer_memory_bytes: self.trainer.trainer_memory_bytes(),
            step: self.trainer.step(),
            accumulated_micro_batches: self.accumulated_micro_batches,
            last_seq: self.last_seq,
            snapshots: self.snapshots.keys().cloned().collect(),
            created_at_unix_s: self.created_at_unix_s,
        }
    }

    /// Runs `f` with the requested `WeightSelector` (`current`, `base`, or `snapshot:<name>`),
    /// always restoring active LoRA weights atomically on exit (even if `f` errors) without
    /// touching accumulated gradients or optimizer state.
    fn with_weights<T>(
        &mut self,
        sel: &WeightSelector,
        f: impl FnOnce(&mut Self, bool) -> Result<T, TrainApiError>,
    ) -> Result<T, TrainApiError> {
        match sel {
            WeightSelector::Current => f(self, true),
            WeightSelector::Base => f(self, false),
            WeightSelector::Snapshot(name) => {
                let target = self.snapshots.get(name).cloned().ok_or_else(|| {
                    TrainApiError::not_found(format!("snapshot `{name}` not found"))
                })?;
                let saved_live = self.trainer.snapshot()?;
                self.trainer.restore_snapshot(&target)?;
                let res = f(self, true);
                let restore_res = self.trainer.restore_snapshot(&saved_live);
                match (res, restore_res) {
                    (Ok(val), Ok(())) => Ok(val),
                    (Err(err), _) => Err(err),
                    (Ok(_), Err(restore_err)) => Err(TrainApiError::from(restore_err)),
                }
            }
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn handle_forward(&mut self, req: ForwardRequest) -> Result<ForwardResponse, TrainApiError> {
        if req.examples.is_empty() || req.examples.len() > MAX_BATCH_EXAMPLES {
            return Err(TrainApiError::bad_request(format!(
                "examples length must be in 1..={MAX_BATCH_EXAMPLES}, got {}",
                req.examples.len()
            )));
        }
        let selector = parse_weight_selector(&req.weights)?;
        let examples: Vec<CausalExample> = req
            .examples
            .iter()
            .map(|e| materialize_example(self.trainer.model().as_ref(), e))
            .collect::<Result<Vec<_>, _>>()?;

        let ex_refs: Vec<&CausalExample> = examples.iter().collect();
        let results = self.with_weights(&selector, |this, apply_lora| {
            let outs = this.trainer.forward_logprobs_batch(&ex_refs, apply_lora)?;
            Ok(outs
                .into_iter()
                .map(|f| ForwardExampleResult {
                    logprobs: f.logprobs,
                    mean_nll: f.mean_nll,
                    supervised_tokens: f.supervised_tokens,
                })
                .collect::<Vec<_>>())
        })?;

        let mut nll_sum = 0.0_f64;
        let mut sup_total = 0_usize;
        for r in &results {
            nll_sum += r.mean_nll * (r.supervised_tokens as f64);
            sup_total += r.supervised_tokens;
        }
        let mean_nll = nll_sum / (sup_total.max(1) as f64);
        self.emit(
            "forward",
            serde_json::json!({
                "weights": req.weights,
                "examples": results.len(),
                "meanNll": mean_nll,
                "supervisedTokens": sup_total,
            }),
        );
        Ok(ForwardResponse {
            weights: req.weights,
            results,
            mean_nll,
            supervised_tokens: sup_total,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn handle_forward_backward(
        &mut self,
        req: ForwardBackwardRequest,
    ) -> Result<ForwardBackwardResponse, TrainApiError> {
        if let Some(seq) = req.seq {
            if let Some((cached_seq, CachedSeqResponse::ForwardBackward(resp))) =
                &self.last_seq_cache
                && *cached_seq == seq
            {
                let mut replayed = resp.clone();
                replayed.replayed = true;
                return Ok(replayed);
            }
            if let Some(last) = self.last_seq
                && seq <= last
            {
                return Err(TrainApiError::conflict(
                    "sequence_conflict",
                    format!("seq {seq} must be strictly greater than last processed seq {last}"),
                ));
            }
        }

        if req.examples.is_empty() || req.examples.len() > MAX_BATCH_EXAMPLES {
            return Err(TrainApiError::bad_request(format!(
                "examples length must be in 1..={MAX_BATCH_EXAMPLES}, got {}",
                req.examples.len()
            )));
        }

        let examples: Vec<CausalExample> = req
            .examples
            .iter()
            .map(|e| materialize_example(self.trainer.model().as_ref(), e))
            .collect::<Result<Vec<_>, _>>()?;
        let total_sup_in_req: usize = examples.iter().map(CausalExample::supervised_tokens).sum();

        // Validate loss payload BEFORE touching GPU gradients so failures leave state untouched.
        match &req.loss {
            ForwardBackwardLoss::CrossEntropy { loss_weight } => {
                if let Some(w) = loss_weight
                    && (!w.is_finite() || *w < 0.0)
                {
                    return Err(TrainApiError::bad_request(format!(
                        "lossWeight must be finite and >= 0, got {w}"
                    )));
                }
            }
            ForwardBackwardLoss::Linear { coeffs } => {
                if coeffs.len() != examples.len() {
                    return Err(TrainApiError::bad_request(format!(
                        "linear coeffs count ({}) != examples count ({})",
                        coeffs.len(),
                        examples.len()
                    )));
                }
                for (i, (ex, c)) in examples.iter().zip(coeffs).enumerate() {
                    if c.len() != ex.seq_len() {
                        return Err(TrainApiError::bad_request(format!(
                            "linear coeffs[{i}] len ({}) != seq_len ({})",
                            c.len(),
                            ex.seq_len()
                        )));
                    }
                    if c.iter().any(|v| !v.is_finite()) {
                        return Err(TrainApiError::bad_request(format!(
                            "linear coeffs[{i}] contains non-finite value"
                        )));
                    }
                }
            }
        }

        if req.zero_grad {
            self.trainer.zero_grad()?;
            self.accumulated_micro_batches = 0;
        }

        let ex_refs: Vec<&CausalExample> = examples.iter().collect();
        let stats = match &req.loss {
            ForwardBackwardLoss::CrossEntropy { loss_weight } => {
                let w = loss_weight.unwrap_or(1.0_f32 / (total_sup_in_req.max(1) as f32));
                self.trainer.forward_backward_sft_batch(&ex_refs, w)?
            }
            ForwardBackwardLoss::Linear { coeffs } => {
                let c_refs: Vec<&[f32]> = coeffs.iter().map(Vec::as_slice).collect();
                self.trainer
                    .forward_backward_linear_batch(&ex_refs, &c_refs)?
            }
        };
        self.accumulated_micro_batches += 1;

        let mut total_loss = 0.0_f64;
        let mut nll_sum = 0.0_f64;
        let mut sup_total = 0_usize;
        let mut results = Vec::with_capacity(stats.len());
        for st in stats {
            total_loss += st.total_loss;
            nll_sum += st.mean_nll * (st.supervised_tokens as f64);
            sup_total += st.supervised_tokens;
            results.push(ForwardBackwardExampleResult {
                total_loss: st.total_loss,
                mean_nll: st.mean_nll,
                supervised_tokens: st.supervised_tokens,
                logprobs: st.logprobs,
            });
        }
        let mean_nll = nll_sum / (sup_total.max(1) as f64);
        let resp = ForwardBackwardResponse {
            results,
            total_loss,
            mean_nll,
            supervised_tokens: sup_total,
            accumulated_micro_batches: self.accumulated_micro_batches,
            replayed: false,
        };
        if let Some(seq) = req.seq {
            self.last_seq = Some(seq);
            self.last_seq_cache = Some((seq, CachedSeqResponse::ForwardBackward(resp.clone())));
        }
        self.emit(
            "forward_backward",
            serde_json::json!({
                "examples": resp.results.len(),
                "totalLoss": resp.total_loss,
                "meanNll": resp.mean_nll,
                "supervisedTokens": resp.supervised_tokens,
                "accumulatedMicroBatches": resp.accumulated_micro_batches,
            }),
        );
        Ok(resp)
    }

    fn handle_optim_step(
        &mut self,
        req: OptimStepRequest,
    ) -> Result<OptimStepResponse, TrainApiError> {
        if let Some(seq) = req.seq {
            if let Some((cached_seq, CachedSeqResponse::OptimStep(resp))) = &self.last_seq_cache
                && *cached_seq == seq
            {
                let mut replayed = resp.clone();
                replayed.replayed = true;
                return Ok(replayed);
            }
            if let Some(last) = self.last_seq
                && seq <= last
            {
                return Err(TrainApiError::conflict(
                    "sequence_conflict",
                    format!("seq {seq} must be strictly greater than last processed seq {last}"),
                ));
            }
        }
        if !req.lr.is_finite() || req.lr <= 0.0 || req.lr > 1.0 {
            return Err(TrainApiError::bad_request(format!(
                "lr must be finite and in (0, 1], got {}",
                req.lr
            )));
        }
        let st = self.trainer.optim_step(req.lr)?;
        self.accumulated_micro_batches = 0;
        let resp = OptimStepResponse {
            step: st.step,
            lr: st.lr,
            grad_norm: st.grad_norm,
            grad_scale: st.grad_scale,
            replayed: false,
        };
        if let Some(seq) = req.seq {
            self.last_seq = Some(seq);
            self.last_seq_cache = Some((seq, CachedSeqResponse::OptimStep(resp.clone())));
        }
        self.emit(
            "optim_step",
            serde_json::json!({
                "step": resp.step,
                "lr": resp.lr,
                "gradNorm": resp.grad_norm,
                "gradScale": resp.grad_scale,
            }),
        );
        Ok(resp)
    }

    fn handle_sample(&mut self, req: SampleRequest) -> Result<SampleResponse, TrainApiError> {
        if req.prompts.is_empty() || req.prompts.len() > MAX_PROMPTS_PER_SAMPLE {
            return Err(TrainApiError::bad_request(format!(
                "prompts length must be in 1..={MAX_PROMPTS_PER_SAMPLE}, got {}",
                req.prompts.len()
            )));
        }
        if req.n == 0 || req.n > MAX_SAMPLES_PER_PROMPT {
            return Err(TrainApiError::bad_request(format!(
                "n must be in 1..={MAX_SAMPLES_PER_PROMPT}, got {}",
                req.n
            )));
        }
        let total_samples = req.prompts.len().saturating_mul(req.n);
        if total_samples > MAX_TOTAL_SAMPLES {
            return Err(TrainApiError::bad_request(format!(
                "prompts.len() * n ({total_samples}) exceeds cap ({MAX_TOTAL_SAMPLES})"
            )));
        }
        if req.max_new_tokens == 0 || req.max_new_tokens > MAX_NEW_TOKENS_CAP {
            return Err(TrainApiError::bad_request(format!(
                "maxNewTokens must be in 1..={MAX_NEW_TOKENS_CAP}, got {}",
                req.max_new_tokens
            )));
        }
        if !req.temperature.is_finite() || req.temperature < 0.0 || req.temperature > 10.0 {
            return Err(TrainApiError::bad_request(format!(
                "temperature must be finite and in [0, 10], got {}",
                req.temperature
            )));
        }
        if !req.top_p.is_finite() || req.top_p <= 0.0 || req.top_p > 1.0 {
            return Err(TrainApiError::bad_request(format!(
                "topP must be finite and in (0, 1], got {}",
                req.top_p
            )));
        }
        if req.stop_token_ids.len() > MAX_STOP_TOKENS {
            return Err(TrainApiError::bad_request(format!(
                "stopTokenIds length exceeds {MAX_STOP_TOKENS}"
            )));
        }

        let selector = parse_weight_selector(&req.weights)?;
        let prompts: Vec<Vec<u32>> = req
            .prompts
            .iter()
            .map(|p| materialize_prompt(self.trainer.model().as_ref(), p))
            .collect::<Result<Vec<_>, _>>()?;

        let stop_token_ids = if req.stop_token_ids.is_empty() {
            self.trainer.model().config().eos_token_ids.clone()
        } else {
            req.stop_token_ids.clone()
        };
        let params = SamplingParams {
            max_new_tokens: req.max_new_tokens,
            temperature: req.temperature,
            top_k: req.top_k,
            top_p: req.top_p,
            stop_token_ids,
        };
        let max_total = prompts
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(1)
            .saturating_add(req.max_new_tokens);

        if self.sampler.is_none() {
            let dev = self.trainer.model().dev.as_ref();
            let cfg = self.trainer.model().config();
            self.sampler = Some(CausalSampler::allocate(dev, cfg, max_total)?);
        }

        let mut local_rng = req.seed.map(SplitMix64::new);
        let decode = req.decode;
        let n_per_prompt = req.n;

        let completions = self.with_weights(&selector, |this, apply_lora| {
            let mut out = Vec::with_capacity(total_samples);
            for (prompt_idx, p_ids) in prompts.iter().enumerate() {
                for _ in 0..n_per_prompt {
                    let rollout = {
                        let sampler = this.sampler.as_mut().ok_or_else(|| {
                            TrainApiError::internal("sampler failed to initialize")
                        })?;
                        let rng_ref = local_rng.as_mut().unwrap_or(&mut this.rng);
                        sampler.generate_rollout(
                            &mut this.trainer,
                            p_ids,
                            &params,
                            apply_lora,
                            rng_ref,
                        )?
                    };
                    let text = if decode {
                        this.trainer
                            .model()
                            .tokenizer()
                            .decode(&rollout.completion_ids, true)
                            .ok()
                    } else {
                        None
                    };
                    out.push(SampledCompletion {
                        prompt_index: prompt_idx,
                        prompt_ids: rollout.prompt_ids,
                        completion_ids: rollout.completion_ids,
                        sampling_logprobs: rollout.sampling_logprobs,
                        entropies: rollout.entropies,
                        finished_eos: rollout.finished_eos,
                        text,
                    });
                }
            }
            Ok(out)
        })?;

        self.emit(
            "sample",
            serde_json::json!({
                "weights": req.weights,
                "prompts": prompts.len(),
                "completions": completions.len(),
            }),
        );
        Ok(SampleResponse {
            weights: req.weights,
            completions,
        })
    }

    fn handle_snapshot(&mut self, name: String) -> Result<SnapshotResponse, TrainApiError> {
        validate_identifier(&name, "snapshot name")?;
        if !self.snapshots.contains_key(&name) && self.snapshots.len() >= MAX_SNAPSHOTS_PER_SESSION
        {
            return Err(TrainApiError::bad_request(format!(
                "session snapshot limit ({MAX_SNAPSHOTS_PER_SESSION}) reached; delete an unused \
                 snapshot first"
            )));
        }
        let snap = self.trainer.snapshot()?;
        let step = snap.step;
        self.snapshots.insert(name.clone(), snap);
        let count = self.snapshots.len();
        self.emit(
            "snapshot",
            serde_json::json!({
                "name": name,
                "step": step,
                "snapshotCount": count,
            }),
        );
        Ok(SnapshotResponse {
            name,
            step,
            snapshot_count: count,
        })
    }

    fn handle_restore(&mut self, name: &str) -> Result<SessionInfoResponse, TrainApiError> {
        validate_identifier(name, "snapshot name")?;
        let snap = self
            .snapshots
            .get(name)
            .cloned()
            .ok_or_else(|| TrainApiError::not_found(format!("snapshot `{name}` not found")))?;
        self.trainer.restore_snapshot(&snap)?;
        self.emit(
            "restore",
            serde_json::json!({
                "name": name,
                "step": self.trainer.step(),
            }),
        );
        Ok(self.info())
    }

    fn handle_delete_snapshot(&mut self, name: &str) -> Result<SessionInfoResponse, TrainApiError> {
        validate_identifier(name, "snapshot name")?;
        if self.snapshots.remove(name).is_none() {
            return Err(TrainApiError::not_found(format!(
                "snapshot `{name}` not found"
            )));
        }
        Ok(self.info())
    }

    fn handle_save_state(
        &mut self,
        out_dir: &FsPath,
        epoch: usize,
        data_cursor: usize,
    ) -> Result<SaveStateResponse, TrainApiError> {
        let meta = self
            .trainer
            .save_state(out_dir, epoch, data_cursor, self.rng.state())?;
        self.emit(
            "save_state",
            serde_json::json!({
                "outDir": out_dir.display().to_string(),
                "step": meta.step,
                "blake3": meta.state_blake3,
            }),
        );
        Ok(SaveStateResponse {
            out_dir: out_dir.display().to_string(),
            step: meta.step,
            epoch: meta.epoch,
            data_cursor: meta.data_cursor,
            state_blake3: meta.state_blake3,
        })
    }

    fn handle_load_state(
        &mut self,
        checkpoint_dir: &FsPath,
    ) -> Result<SessionInfoResponse, TrainApiError> {
        let meta = self.trainer.load_state(checkpoint_dir)?;
        self.rng = SplitMix64::from_state(meta.rng_state);
        self.accumulated_micro_batches = 0;
        self.last_seq_cache = None;
        self.emit(
            "load_state",
            serde_json::json!({
                "checkpointDir": checkpoint_dir.display().to_string(),
                "step": meta.step,
                "epoch": meta.epoch,
            }),
        );
        Ok(self.info())
    }

    fn handle_export(
        &mut self,
        out_dir: &FsPath,
        prompt_digest: &str,
    ) -> Result<ExportPeftResponse, TrainApiError> {
        self.trainer.export_peft(out_dir, prompt_digest)?;
        let resp = ExportPeftResponse {
            out_dir: out_dir.display().to_string(),
            step: self.trainer.step(),
            trainable_params: self.trainer.trainable_param_count(),
        };
        self.emit(
            "export",
            serde_json::json!({
                "outDir": resp.out_dir,
                "step": resp.step,
                "trainableParams": resp.trainable_params,
            }),
        );
        Ok(resp)
    }

    fn run_loop(mut self, mut rx: mpsc::Receiver<TrainCommand>) {
        while let Some(cmd) = rx.blocking_recv() {
            match cmd {
                TrainCommand::Info { reply } => {
                    let _ = reply.send(Ok(self.info()));
                }
                TrainCommand::Forward { req, reply } => {
                    let _ = reply.send(self.handle_forward(req));
                }
                TrainCommand::ForwardBackward { req, reply } => {
                    let _ = reply.send(self.handle_forward_backward(req));
                }
                TrainCommand::OptimStep { req, reply } => {
                    let _ = reply.send(self.handle_optim_step(req));
                }
                TrainCommand::Sample { req, reply } => {
                    let _ = reply.send(self.handle_sample(req));
                }
                TrainCommand::Snapshot { name, reply } => {
                    let _ = reply.send(self.handle_snapshot(name));
                }
                TrainCommand::RestoreSnapshot { name, reply } => {
                    let _ = reply.send(self.handle_restore(&name));
                }
                TrainCommand::DeleteSnapshot { name, reply } => {
                    let _ = reply.send(self.handle_delete_snapshot(&name));
                }
                TrainCommand::SaveState {
                    out_dir,
                    epoch,
                    data_cursor,
                    reply,
                } => {
                    let _ = reply.send(self.handle_save_state(&out_dir, epoch, data_cursor));
                }
                TrainCommand::LoadState {
                    checkpoint_dir,
                    reply,
                } => {
                    let _ = reply.send(self.handle_load_state(&checkpoint_dir));
                }
                TrainCommand::ExportPeft {
                    out_dir,
                    prompt_digest,
                    reply,
                } => {
                    let _ = reply.send(self.handle_export(&out_dir, &prompt_digest));
                }
                TrainCommand::Shutdown { reply } => {
                    self.emit("session_closed", serde_json::json!({}));
                    let _ = reply.send(());
                    break;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Axum Router & HTTP Handlers (`/v1/train/*`)
// ---------------------------------------------------------------------------

/// Builds the `/v1/train/*` sub-router mounted inside [`crate::build_unified_router`].
pub fn build_train_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/train/presets", get(list_train_presets))
        .route(
            "/train/openapi.json",
            get(crate::train_extras::get_train_openapi),
        )
        .route("/train/plan", post(crate::train_extras::post_train_plan))
        .route(
            "/train/trace-import",
            post(crate::train_extras::post_trace_import),
        )
        .route(
            "/train/artifacts/verify",
            post(crate::train_extras::post_verify_artifact),
        )
        .route(
            "/train/worker/register",
            post(crate::train_worker::post_worker_register),
        )
        .route(
            "/train/worker/enqueue",
            post(crate::train_worker::post_worker_enqueue),
        )
        .route(
            "/train/worker/lease",
            post(crate::train_worker::post_worker_lease),
        )
        .route(
            "/train/worker/heartbeat",
            post(crate::train_worker::post_worker_heartbeat),
        )
        .route(
            "/train/worker/park",
            post(crate::train_worker::post_worker_park),
        )
        .route(
            "/train/worker/complete",
            post(crate::train_worker::post_worker_complete),
        )
        .route(
            "/train/worker/status",
            get(crate::train_worker::get_worker_status),
        )
        .route(
            "/train/universal/capabilities",
            get(crate::universal_train::get_universal_capabilities),
        )
        .route(
            "/train/universal/import/run",
            post(crate::universal_train::post_universal_import_run),
        )
        .route("/train/preview", post(preview_train_dataset))
        .route("/train/clean", post(clean_train_dataset))
        .route("/train/synth", post(synth_train_dataset))
        .route(
            "/train/synth-factory",
            post(crate::train_flywheel::post_synth_factory),
        )
        .route(
            "/train/eval-gate",
            post(crate::train_flywheel::post_eval_gate),
        )
        .route(
            "/train/audio-flywheel",
            post(crate::train_flywheel::post_audio_flywheel),
        )
        .route(
            "/train/inspect-tokens",
            post(crate::train_dx::post_inspect_tokens),
        )
        .route("/train/probe", post(crate::train_dx::post_preflight_probe))
        .route(
            "/train/export-gguf",
            post(crate::train_dx::post_export_gguf),
        )
        .route(
            "/train/curriculum-export",
            post(crate::train_dx::post_curriculum_export),
        )
        .route(
            "/train/feedback",
            post(crate::train_feedback::post_feedback).get(crate::train_feedback::list_feedback),
        )
        .route(
            "/train/feedback/{id}",
            delete(crate::train_feedback::delete_feedback),
        )
        .route(
            "/train/feedback/promote",
            post(crate::train_feedback::promote_feedback),
        )
        .route("/train/merge", post(merge_train_adapter))
        .route("/train/push", post(push_train_artifact))
        .route("/train/runs", get(list_train_runs))
        .route("/train/runs/{id}/details", get(get_train_run_details))
        .route("/train/jobs", post(start_train_job).get(list_train_jobs))
        .route(
            "/train/jobs/{id}",
            get(get_train_job).delete(delete_train_job),
        )
        .route("/train/jobs/{id}/events", get(train_job_events))
        .route("/train/jobs/{id}/pause", post(pause_train_job))
        .route("/train/jobs/{id}/resume", post(resume_train_job))
        .route("/train/jobs/{id}/compare", post(compare_train_job))
        .route("/train/jobs/{id}/mount", post(mount_train_job_adapter))
        .route(
            "/train/mounted",
            get(get_mounted_adapter).delete(unmount_live_adapter),
        )
        .route("/train/mounted/chat", post(chat_with_mounted_adapter))
        .route("/train/sessions", post(create_session).get(list_sessions))
        .route(
            "/train/sessions/{id}",
            get(get_session).delete(delete_session),
        )
        .route("/train/sessions/{id}/events", get(session_events))
        .route(
            "/train/sessions/{id}/render",
            post(crate::train_extras::post_session_render),
        )
        .route(
            "/train/sessions/{id}/agent_rollout",
            post(crate::train_flywheel::post_session_agent_rollout),
        )
        .route("/train/sessions/{id}/forward", post(session_forward))
        .route(
            "/train/sessions/{id}/forward_backward",
            post(session_forward_backward),
        )
        .route("/train/sessions/{id}/optim_step", post(session_optim_step))
        .route("/train/sessions/{id}/sample", post(session_sample))
        .route("/train/sessions/{id}/snapshot", post(session_snapshot))
        .route("/train/sessions/{id}/restore", post(session_restore))
        .route(
            "/train/sessions/{id}/snapshots/{name}",
            delete(session_delete_snapshot),
        )
        .route("/train/sessions/{id}/save_state", post(session_save_state))
        .route("/train/sessions/{id}/load_state", post(session_load_state))
        .route("/train/sessions/{id}/export", post(session_export))
        .with_state(state)
}

fn lookup_session(state: &TensaServerState, id: &str) -> Result<SessionHandle, TrainApiError> {
    validate_identifier(id, "session id")?;
    crate::train_manager(state)
        .sessions
        .get(id)
        .map(|e| e.value().clone())
        .ok_or_else(|| TrainApiError::not_found(format!("training session `{id}` not found")))
}

/// `POST /v1/train/jobs` — launches a background single-GPU SFT job with Auto-Config,
/// automatic held-out validation, early stopping, and Before vs After comparison reporting.
#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
async fn start_train_job(
    State(state): State<TensaServerState>,
    Json(req): Json<StartTrainJobRequest>,
) -> Response {
    let permit = match Arc::clone(&crate::train_manager(&state).session_slots).try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return TrainApiError::capacity(format!(
                "maximum concurrent GPU training slots ({}) reached; wait for an active job or \
                 close a training session first",
                crate::train_manager(&state).config.max_sessions
            ))
            .into_response();
        }
    };

    let model_dir = match resolve_model_path_async(
        &req.model,
        &crate::train_manager(&state).config.allowed_model_roots,
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let out_dir = match resolve_output_dir(
        &req.out_dir,
        "outDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        false,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };

    if req.data_path.is_none() && req.inline_data.is_none() {
        return TrainApiError::bad_request(
            "either `dataPath` or `inlineData` must be provided".to_owned(),
        )
        .into_response();
    }
    if let Some(ref raw) = req.inline_data
        && (raw.trim().is_empty() || raw.len() > MAX_INLINE_DATA_BYTES)
    {
        return TrainApiError::bad_request(format!(
            "`inlineData` must be non-empty and <= {MAX_INLINE_DATA_BYTES} bytes"
        ))
        .into_response();
    }
    let resolved_data_path = if let Some(ref dp) = req.data_path {
        let trimmed = dp.trim();
        if let Some(spec) = HfDatasetSpec::parse(trimmed)
            .map_err(|e| TrainApiError::bad_request(e.to_string()))
            .transpose()
        {
            match spec {
                Ok(parsed) => {
                    let opts = HfDatasetPullOptions::from_env();
                    match resolve_or_download_hf_dataset(&parsed, &opts).await {
                        Ok((local_dir, _)) => Some(local_dir),
                        Err(e) => {
                            return TrainApiError::bad_request(format!(
                                "failed to pull HuggingFace dataset `{trimmed}`: {e}"
                            ))
                            .into_response();
                        }
                    }
                }
                Err(e) => return e.into_response(),
            }
        } else {
            match resolve_output_dir(
                trimmed,
                "dataPath",
                crate::train_manager(&state)
                    .config
                    .allowed_output_root
                    .as_deref(),
                true,
            ) {
                Ok(p) => Some(p),
                Err(e) => return e.into_response(),
            }
        }
    } else {
        None
    };

    let resolved_eval_path = if let Some(ref ep) = req.eval_data_path
        && !ep.trim().is_empty()
    {
        let trimmed = ep.trim();
        if let Some(spec) = HfDatasetSpec::parse(trimmed)
            .map_err(|e| TrainApiError::bad_request(e.to_string()))
            .transpose()
        {
            match spec {
                Ok(parsed) => {
                    let opts = HfDatasetPullOptions::from_env();
                    match resolve_or_download_hf_dataset(&parsed, &opts).await {
                        Ok((local_dir, _)) => Some(local_dir),
                        Err(e) => {
                            return TrainApiError::bad_request(format!(
                                "failed to pull HuggingFace eval dataset `{trimmed}`: {e}"
                            ))
                            .into_response();
                        }
                    }
                }
                Err(e) => return e.into_response(),
            }
        } else {
            match resolve_output_dir(
                trimmed,
                "evalDataPath",
                crate::train_manager(&state)
                    .config
                    .allowed_output_root
                    .as_deref(),
                true,
            ) {
                Ok(p) => Some(p),
                Err(e) => return e.into_response(),
            }
        }
    } else {
        None
    };

    let inline_ext = match req
        .inline_format
        .as_deref()
        .unwrap_or("jsonl")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "jsonl" => "jsonl",
        "csv" => "csv",
        "tsv" => "tsv",
        "md" => "md",
        "txt" => "txt",
        other => {
            return TrainApiError::bad_request(format!(
                "unsupported `inlineFormat` `{other}` (expected jsonl, csv, tsv, md, txt)"
            ))
            .into_response();
        }
    };

    let cfg_peek = match CausalLmConfig::from_file(&model_dir.join("config.json")) {
        Ok(c) => c,
        Err(e) => {
            return TrainApiError::bad_request(format!("failed to read model config.json: {e}"))
                .into_response();
        }
    };

    let approx_rows = if let Some(ref p) = resolved_data_path {
        count_jsonl_examples(p).unwrap_or(32).max(1)
    } else {
        req.inline_data
            .as_ref()
            .map_or(32, |s| s.lines().filter(|l| !l.trim().is_empty()).count())
            .max(1)
    };
    let mut plan = derive_auto_sft_config(approx_rows, 0, cfg_peek.hidden_size);
    if let Some(ref q) = req.quant {
        match parse_quant_mode(q, 64) {
            Ok(qm) => plan.quant = qm,
            Err(e) => return e.into_response(),
        }
    }
    if let Some(r) = req.rank {
        if r == 0 || r > 1024 {
            return TrainApiError::bad_request("`rank` must be in 1..=1024".to_owned())
                .into_response();
        }
        plan.rank = r;
        #[allow(clippy::cast_precision_loss)]
        {
            plan.alpha = (r * 2) as f32;
        }
    }
    if let Some(ep) = req.epochs {
        if ep == 0 || ep > 100 {
            return TrainApiError::bad_request("`epochs` must be in 1..=100".to_owned())
                .into_response();
        }
        plan.epochs = ep;
    }
    if let Some(lr) = req.lr {
        if !lr.is_finite() || lr <= 0.0 || lr > 1.0 {
            return TrainApiError::bad_request("`lr` must be finite in (0, 1]".to_owned())
                .into_response();
        }
        plan.lr = lr;
    }
    if let Some(msl) = req.max_seq_len {
        if !(16..=MAX_SEQ_LEN).contains(&msl) {
            return TrainApiError::bad_request(format!(
                "`maxSeqLen` must be in 16..={MAX_SEQ_LEN}"
            ))
            .into_response();
        }
        plan.max_seq_len = msl;
    } else if let Some(ref p) = resolved_data_path
        && let Some((auto_msl, p95)) = estimate_auto_max_seq_len(p, &model_dir, 0)
    {
        plan.max_seq_len = auto_msl;
        plan.rationale = format!(
            "{} · auto max_seq_len={auto_msl} (p95={p95} tok)",
            plan.rationale
        );
    }

    // Release any previously hot-mounted inference engine before starting GPU training so VRAM is
    // never oversubscribed on single-GPU machines.
    let req_method_str = req
        .method
        .as_deref()
        .unwrap_or("auto")
        .trim()
        .to_ascii_lowercase();
    let explicit_lora_kind = match req_method_str.as_str() {
        "auto" => None,
        "sft_lora" => Some(DetectedDatasetKind::Sft),
        "dpo" => Some(DetectedDatasetKind::Dpo),
        "grpo" => Some(DetectedDatasetKind::Grpo),
        _ => None,
    };
    let mut local_track_method = match req_method_str.as_str() {
        "asr" => Some(crate::train_local_tracks::LocalTrackMethod::Asr {
            encoder_policy: req
                .encoder_policy
                .clone()
                .unwrap_or_else(|| "lora".to_owned()),
            projector_policy: req
                .projector_policy
                .clone()
                .unwrap_or_else(|| "full".to_owned()),
            llm_policy: req.llm_policy.clone().unwrap_or_else(|| "lora".to_owned()),
            kl_coef: req.kl_coef.unwrap_or(0.05).clamp(0.0, 10.0),
            rank: plan.rank,
        }),
        "reranker" => Some(crate::train_local_tracks::LocalTrackMethod::Reranker {
            num_layers: req.num_layers,
            qat_bits: req.qat_bits,
            teacher_kl_weight: req.teacher_kl_weight.unwrap_or(0.0).clamp(0.0, 10.0),
            base_score_weight: req.base_score_weight.unwrap_or(0.0).clamp(0.0, 10.0),
        }),
        _ => None,
    };
    let unified_full_method = match req_method_str.as_str() {
        "auto" | "sft_lora" | "dpo" | "grpo" | "asr" | "reranker" => None,
        "simpo" | "orpo" | "kto" => {
            return TrainApiError::bad_request(format!(
                "`method: \"{req_method_str}\"` executes via `TrainRecipeV2` on the Remote Worker \
                 Queue (`POST /v1/train/worker/enqueue`) or `tensa train run`; local Studio jobs \
                 support `auto`, `sft_lora`, `dpo`, `grpo`, `full_ft`, `full_qat`, `distill`, \
                 `asr`, and `reranker`"
            ))
            .into_response();
        }
        "full_ft" => Some(crate::train_flywheel::LocalUnifiedMethod::FullFt),
        "full_qat" => {
            let bits = req.qat_bits.unwrap_or(4);
            if !matches!(bits, 4 | 8) {
                return TrainApiError::bad_request("`qatBits` must be 4 or 8".to_owned())
                    .into_response();
            }
            Some(crate::train_flywheel::LocalUnifiedMethod::FullQat {
                bits,
                export_quantized: req.export_quantized.unwrap_or(true),
            })
        }
        "distill" => {
            let teacher_model = if let Some(ref tm) = req.teacher_model
                && !tm.trim().is_empty()
            {
                match resolve_model_path_async(
                    tm.trim(),
                    &crate::train_manager(&state).config.allowed_model_roots,
                )
                .await
                {
                    Ok(p) => Some(p),
                    Err(e) => return e.into_response(),
                }
            } else {
                None
            };
            let teacher_cache = if let Some(ref tc) = req.teacher_cache
                && !tc.trim().is_empty()
            {
                match resolve_output_dir(
                    tc.trim(),
                    "teacherCache",
                    crate::train_manager(&state)
                        .config
                        .allowed_output_root
                        .as_deref(),
                    true,
                ) {
                    Ok(p) => Some(p),
                    Err(e) => return e.into_response(),
                }
            } else {
                None
            };
            if teacher_model.is_none() && teacher_cache.is_none() {
                return TrainApiError::bad_request(
                    "`method: \"distill\"` requires `teacherModel` or `teacherCache`".to_owned(),
                )
                .into_response();
            }
            Some(crate::train_flywheel::LocalUnifiedMethod::Distill {
                teacher_model,
                teacher_cache,
            })
        }
        other => {
            return TrainApiError::bad_request(format!(
                "unsupported `method` `{other}` (expected auto, sft_lora, dpo, grpo, full_ft, \
                 full_qat, distill)"
            ))
            .into_response();
        }
    };
    let req_fp8 = req.fp8.unwrap_or(false);
    let req_varlen_packing = req.varlen_packing.unwrap_or(true);

    let system_prompt = match req.system_prompt {
        Some(ref s) if s.len() > 4096 => {
            return TrainApiError::bad_request("`systemPrompt` must be <= 4096 bytes".to_owned())
                .into_response();
        }
        Some(s) => {
            let trimmed = s.trim().to_owned();
            (!trimmed.is_empty()).then_some(trimmed)
        }
        None => None,
    };
    let mut job_cfg = SftJobConfig::from_auto_plan(&plan, out_dir.clone());
    job_cfg.compare_samples = req.compare_samples.unwrap_or(3).min(8);
    job_cfg.seed = req.seed.unwrap_or(42);
    if let Some(ref targets_spec) = req.targets
        && !targets_spec.trim().is_empty()
    {
        if let Err(e) = LoraTarget::parse_spec(targets_spec) {
            return TrainApiError::bad_request(e.to_string()).into_response();
        }
        job_cfg.targets = targets_spec.trim().to_owned();
    }
    if let Some(na) = req.neftune_alpha {
        if !na.is_finite() || !(0.0..=50.0).contains(&na) {
            return TrainApiError::bad_request("`neftuneAlpha` must be in 0..=50".to_owned())
                .into_response();
        }
        job_cfg.neftune_alpha = na;
    }
    if let Some(ref raw_init) = req.init_adapter
        && !raw_init.trim().is_empty()
    {
        match resolve_output_dir(
            raw_init.trim(),
            "initAdapter",
            crate::train_manager(&state)
                .config
                .allowed_output_root
                .as_deref(),
            true,
        ) {
            Ok(p) => job_cfg.init_adapter = Some(p),
            Err(e) => return e.into_response(),
        }
    }

    if let Ok(mut g) = crate::train_manager(&state).mounted.write() {
        *g = None;
    }
    let reclaimed_inference = state.models.unload_all_idle().await;
    if reclaimed_inference > 0 {
        tracing::info!(
            reclaimed_inference,
            "unloaded idle inference models before launching local training job"
        );
    }

    let quant_str = if unified_full_method.is_some() {
        "bf16".to_owned()
    } else {
        match plan.quant {
            BaseQuantMode::Bf16 => "bf16",
            BaseQuantMode::Q8 { .. } => "q8",
            BaseQuantMode::Q4 { .. } => "q4",
            BaseQuantMode::DynamicQ4 { .. } => "dynamic_q4",
        }
        .to_owned()
    };
    let effective_rank = if unified_full_method.is_some() {
        0
    } else {
        plan.rank
    };

    let job_id = format!("job_{}", Uuid::new_v4().simple());
    let created_at_unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let initial_info = TrainJobInfo {
        job_id: job_id.clone(),
        status: "running".to_owned(),
        phase: "loading_model".to_owned(),
        phase_detail: Some(format!("Loading {} weights onto GPU…", req.model.trim())),
        model: model_dir.display().to_string(),
        out_dir: out_dir.display().to_string(),
        quant: quant_str,
        rank: effective_rank,
        epochs: plan.epochs,
        current_epoch: 0,
        step: 0,
        total_steps: 0,
        progress: 0.0,
        train_nll: None,
        val_nll: None,
        best_val_nll: None,
        tokens_per_sec: None,
        elapsed_secs: Some(0.0),
        eta_secs: None,
        rationale: plan.rationale.clone(),
        created_at_unix_s,
        report: None,
        error: None,
    };

    let state_arc = Arc::new(RwLock::new(initial_info.clone()));
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let pause_ctrl = Arc::new(PauseControl::default());
    let (events_tx, _) = broadcast::channel::<TrainJobEvent>(EVENT_CHANNEL_CAPACITY);

    crate::train_manager(&state).jobs.insert(
        job_id.clone(),
        JobHandle {
            state: Arc::clone(&state_arc),
            cancel: Arc::clone(&cancel_flag),
            pause_ctrl: Arc::clone(&pause_ctrl),
            events: events_tx.clone(),
        },
    );

    let inline_data = req.inline_data;
    let reward_spec = req.reward;
    let req_model_label = req.model.clone();
    let quant_label_for_db = initial_info.quant.clone();
    let job_id_for_db = job_id.clone();

    let spawn_res = thread::Builder::new()
        .name(format!("tensa-train-job-{job_id}"))
        .spawn(move || {
            let _permit = permit;
            let run = (|| -> Result<SftJobReport, String> {
                let data_file = if let Some(p) = resolved_data_path {
                    p
                } else {
                    let raw = inline_data.as_deref().unwrap_or("");
                    std::fs::create_dir_all(&out_dir)
                        .map_err(|e| format!("failed to create output dir: {e}"))?;
                    let f = out_dir.join(format!("uploaded_data.{inline_ext}"));
                    std::fs::write(&f, raw)
                        .map_err(|e| format!("failed to write uploaded dataset: {e}"))?;
                    f
                };

                let kind = explicit_lora_kind.unwrap_or_else(|| {
                    detect_dataset_kind(&data_file).unwrap_or(DetectedDatasetKind::Sft)
                });
                let mode_tag = if let Some(ref um) = unified_full_method {
                    match um {
                        crate::train_flywheel::LocalUnifiedMethod::FullFt => "studio_full_ft",
                        crate::train_flywheel::LocalUnifiedMethod::FullQat { .. } => {
                            "studio_full_qat"
                        }
                        crate::train_flywheel::LocalUnifiedMethod::Distill { .. } => {
                            "studio_distill"
                        }
                    }
                } else {
                    match kind {
                        DetectedDatasetKind::Dpo => "studio_dpo",
                        DetectedDatasetKind::Grpo => "studio_grpo",
                        _ => "studio_sft",
                    }
                };
                record_train_run_start(
                    &job_id_for_db,
                    mode_tag,
                    &req_model_label,
                    &quant_label_for_db,
                    if unified_full_method.is_some() {
                        0
                    } else {
                        plan.rank
                    },
                    &out_dir,
                );

                let backend = Arc::new(
                    tensa::DefaultBackend::open()
                        .map_err(|e| format!("GPU backend init failed: {e}"))?,
                );
                let job_started = Instant::now();

                if local_track_method.is_none() && req_method_str == "auto" {
                    if kind == DetectedDatasetKind::Asr {
                        local_track_method =
                            Some(crate::train_local_tracks::LocalTrackMethod::Asr {
                                encoder_policy: "lora".to_owned(),
                                projector_policy: "full".to_owned(),
                                llm_policy: "lora".to_owned(),
                                kl_coef: 0.05,
                                rank: plan.rank,
                            });
                    } else if kind == DetectedDatasetKind::Reranker {
                        local_track_method =
                            Some(crate::train_local_tracks::LocalTrackMethod::Reranker {
                                num_layers: req.num_layers,
                                qat_bits: req.qat_bits,
                                teacher_kl_weight: req.teacher_kl_weight.unwrap_or(0.0),
                                base_score_weight: req.base_score_weight.unwrap_or(0.0),
                            });
                    }
                }
                if let Some(ref lt) = local_track_method {
                    return crate::train_local_tracks::run_studio_local_track_job(
                        backend,
                        &model_dir,
                        &req_model_label,
                        &data_file,
                        resolved_eval_path.as_deref(),
                        &out_dir,
                        lt,
                        plan.epochs,
                        plan.lr,
                        plan.max_seq_len,
                        job_started,
                        &state_arc,
                        &events_tx,
                        cancel_flag.as_ref(),
                        pause_ctrl.as_ref(),
                    );
                }

                if let Some(ref um) = unified_full_method {
                    return crate::train_flywheel::run_studio_full_or_distill_job(
                        backend,
                        &model_dir,
                        &data_file,
                        resolved_eval_path.as_deref(),
                        &out_dir,
                        um,
                        plan.epochs,
                        plan.lr,
                        req_fp8,
                        req_varlen_packing,
                        plan.max_seq_len,
                        system_prompt.as_deref(),
                        job_started,
                        &state_arc,
                        &events_tx,
                        cancel_flag.as_ref(),
                        pause_ctrl.as_ref(),
                    );
                }

                let model = Arc::new(
                    CausalLmModel::load_with_quant(backend, &model_dir, plan.quant)
                        .map_err(|e| format!("model load failed: {e}"))?
                        .with_system_prompt(system_prompt.as_deref()),
                );
                let eos = model.config().eos_token_ids.first().copied();
                if let Ok(mut guard) = state_arc.write() {
                    guard.phase = "tokenizing".to_owned();
                    guard.phase_detail =
                        Some("Tokenizing dataset & preparing zero-copy mmap cache…".to_owned());
                }

                match kind {
                    DetectedDatasetKind::Dpo => run_studio_dpo_job(
                        model,
                        &data_file,
                        resolved_eval_path.as_deref(),
                        &out_dir,
                        &req_model_label,
                        &quant_label_for_db,
                        &job_cfg,
                        plan.max_seq_len,
                        eos,
                        job_started,
                        &state_arc,
                        &events_tx,
                        cancel_flag.as_ref(),
                        pause_ctrl.as_ref(),
                    ),
                    DetectedDatasetKind::Grpo => run_studio_grpo_job(
                        model,
                        &data_file,
                        resolved_eval_path.as_deref(),
                        &out_dir,
                        &req_model_label,
                        &quant_label_for_db,
                        &job_cfg,
                        plan.max_seq_len,
                        reward_spec.as_deref(),
                        job_started,
                        &state_arc,
                        &events_tx,
                        cancel_flag.as_ref(),
                        pause_ctrl.as_ref(),
                    ),
                    _ => {
                        let tok_hash = compute_tokenizer_fingerprint(&model_dir);
                        let (tok_ds, _, _) = load_or_build_tokenized_dataset(
                            &data_file,
                            &default_tok_cache_dir(),
                            model.tokenizer(),
                            &tok_hash,
                            model.chat_template(),
                            &tok_hash,
                            eos,
                            plan.max_seq_len,
                        )
                        .map_err(|e| format!("dataset load failed: {e}"))?;
                        let explicit_eval = match resolved_eval_path {
                            Some(ref ep) => Some(
                                load_sft_jsonl_with_template(
                                    ep,
                                    model.tokenizer(),
                                    model.chat_template(),
                                    eos,
                                    plan.max_seq_len,
                                )
                                .map_err(|e| format!("eval dataset load failed: {e}"))?,
                            ),
                            None => None,
                        };
                        let mut eff_cfg = job_cfg.clone();
                        if explicit_eval.is_some() {
                            eff_cfg.val_ratio = 0.0;
                        }

                        let state_cb = Arc::clone(&state_arc);
                        let tx_cb = events_tx.clone();
                        let pause_cb = Arc::clone(&pause_ctrl);
                        let cancel_cb = Arc::clone(&cancel_flag);
                        run_sft_job_dataset(
                            model,
                            &tok_ds,
                            explicit_eval.as_deref(),
                            &eff_cfg,
                            cancel_flag.as_ref(),
                            move |ev| {
                                let is_terminal = matches!(ev, TrainJobEvent::Completed { .. });
                                let cancelled_now = if is_terminal {
                                    false
                                } else {
                                    pause_cb.wait_if_paused(cancel_cb.as_ref())
                                };
                                if let Ok(mut guard) = state_cb.write() {
                                    let elapsed = job_started.elapsed().as_secs_f64();
                                    guard.elapsed_secs = Some(elapsed);
                                    let can_update_phase =
                                        !cancelled_now && guard.status == "running";
                                    match &ev {
                                        TrainJobEvent::Started {
                                            total_steps,
                                            epochs,
                                            ..
                                        } => {
                                            if can_update_phase {
                                                guard.phase = "training".to_owned();
                                                guard.phase_detail = Some(format!(
                                                    "Training started ({epochs} passes, \
                                                     {total_steps} steps)…"
                                                ));
                                            }
                                            guard.total_steps = *total_steps;
                                            guard.epochs = *epochs;
                                        }
                                        TrainJobEvent::Step {
                                            epoch,
                                            epochs,
                                            step,
                                            total_steps,
                                            progress,
                                            train_nll,
                                            tok_per_sec,
                                            ..
                                        } => {
                                            if can_update_phase {
                                                guard.phase = "training".to_owned();
                                                guard.phase_detail = Some(format!(
                                                    "Pass {epoch}/{epochs} · Step \
                                                     {step}/{total_steps}"
                                                ));
                                            }
                                            guard.current_epoch = *epoch;
                                            guard.step = *step;
                                            guard.total_steps = *total_steps;
                                            guard.progress = *progress;
                                            guard.train_nll = Some(*train_nll);
                                            guard.tokens_per_sec = Some(*tok_per_sec);
                                            if *progress > 0.02 && *progress < 1.0 {
                                                guard.eta_secs = Some(
                                                    (elapsed * (1.0 - *progress) / *progress)
                                                        .max(0.0),
                                                );
                                            } else {
                                                guard.eta_secs = Some(0.0);
                                            }
                                        }
                                        TrainJobEvent::Eval {
                                            epoch,
                                            epochs,
                                            val_nll,
                                            best_val_nll,
                                            ..
                                        } => {
                                            if can_update_phase {
                                                guard.phase = "evaluating".to_owned();
                                                guard.phase_detail = Some(format!(
                                                    "Checked held-out validation (pass \
                                                     {epoch}/{epochs})"
                                                ));
                                            }
                                            guard.current_epoch = *epoch;
                                            guard.val_nll = Some(*val_nll);
                                            guard.best_val_nll = Some(*best_val_nll);
                                        }
                                        TrainJobEvent::Comparison { .. } => {
                                            if can_update_phase {
                                                guard.phase = "evaluating".to_owned();
                                                guard.phase_detail = Some(
                                                    "Generating Before vs After comparison \
                                                     samples…"
                                                        .to_owned(),
                                                );
                                            }
                                            guard.eta_secs = Some(0.0);
                                        }
                                        TrainJobEvent::Paused | TrainJobEvent::Resumed => {}
                                        TrainJobEvent::Completed { .. } => {
                                            guard.phase = "completed".to_owned();
                                            guard.phase_detail = None;
                                            guard.eta_secs = Some(0.0);
                                        }
                                    }
                                }
                                let _ = tx_cb.send(ev);
                            },
                        )
                        .map_err(|e| e.to_string())
                    }
                }
            })();

            if let Ok(mut guard) = state_arc.write() {
                match run {
                    Ok(report) => {
                        guard.status = if report.cancelled {
                            "cancelled".to_owned()
                        } else {
                            "completed".to_owned()
                        };
                        guard.phase = guard.status.clone();
                        guard.phase_detail = None;
                        guard.progress = if report.cancelled {
                            guard.progress
                        } else {
                            1.0
                        };
                        record_train_run_finish(
                            &job_id_for_db,
                            if report.cancelled {
                                "failed"
                            } else {
                                "succeeded"
                            },
                            &serde_json::json!({
                                "initialTrainNll": report.initial_train_nll,
                                "finalTrainNll": report.final_train_nll,
                                "bestValNll": report.best_val_nll,
                                "elapsedSecs": report.elapsed_secs,
                                "stepsCompleted": report.steps_completed,
                            }),
                        );
                        guard.report = Some(report);
                    }
                    Err(err) => {
                        record_train_run_finish(
                            &job_id_for_db,
                            "failed",
                            &serde_json::json!({ "error": err }),
                        );
                        guard.status = "failed".to_owned();
                        guard.phase = "failed".to_owned();
                        guard.phase_detail = None;
                        guard.error = Some(err);
                    }
                }
            }
        });

    if let Err(err) = spawn_res {
        crate::train_manager(&state).jobs.remove(&job_id);
        return TrainApiError::internal(format!("failed to spawn train job thread: {err}"))
            .into_response();
    }

    (StatusCode::CREATED, Json(initial_info)).into_response()
}

/// `GET /v1/train/jobs`
async fn list_train_jobs(State(state): State<TensaServerState>) -> Response {
    let mut jobs: Vec<TrainJobInfo> = crate::train_manager(&state)
        .jobs
        .iter()
        .filter_map(|e| e.value().state.read().ok().map(|g| g.clone()))
        .collect();
    jobs.sort_by_key(|a| std::cmp::Reverse(a.created_at_unix_s));
    Json(serde_json::json!({ "jobs": jobs })).into_response()
}

/// `GET /v1/train/jobs/{id}`
async fn get_train_job(State(state): State<TensaServerState>, Path(id): Path<String>) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(entry) = mgr.jobs.get(&id) else {
        return TrainApiError::not_found(format!("training job `{id}` not found")).into_response();
    };
    let info = entry.value().state.read().map(|g| g.clone());
    match info {
        Ok(i) => Json(i).into_response(),
        Err(_) => TrainApiError::internal("job state lock poisoned".to_owned()).into_response(),
    }
}

/// `DELETE /v1/train/jobs/{id}` — cancels a running job or removes a finished job record.
async fn delete_train_job(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(entry) = mgr.jobs.get(&id) else {
        return TrainApiError::not_found(format!("training job `{id}` not found")).into_response();
    };
    let is_active = entry
        .value()
        .state
        .read()
        .is_ok_and(|g| matches!(g.status.as_str(), "running" | "paused"));
    if is_active {
        entry.value().cancel.store(true, Ordering::Release);
        entry.value().pause_ctrl.cancel_and_wake();
        return Json(serde_json::json!({ "jobId": id, "status": "cancelling" })).into_response();
    }
    drop(entry);
    crate::train_manager(&state).jobs.remove(&id);
    Json(serde_json::json!({ "jobId": id, "deleted": true })).into_response()
}

/// `POST /v1/train/jobs/{id}/pause` — pauses a running job at the next step boundary so single-GPU
/// inference (`tensa serve`) gets full GPU priority without cancelling training (`clade:DES-559`).
async fn pause_train_job(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(entry) = mgr.jobs.get(&id) else {
        return TrainApiError::not_found(format!("training job `{id}` not found")).into_response();
    };
    let Ok(mut guard) = entry.value().state.write() else {
        return TrainApiError::internal("job state lock poisoned".to_owned()).into_response();
    };
    if guard.status != "running" {
        return TrainApiError::conflict(
            "invalid_job_state",
            format!("cannot pause job `{id}` in status `{}`", guard.status),
        )
        .into_response();
    }
    guard.status = "paused".to_owned();
    guard.phase = "paused".to_owned();
    guard.phase_detail = Some("Paused — GPU yielded to inference".to_owned());
    // Enforce lock ordering `job.state -> pause_ctrl.state` to prevent pause/resume races.
    entry.value().pause_ctrl.pause();
    let _ = entry.value().events.send(TrainJobEvent::Paused);
    drop(guard);
    Json(serde_json::json!({ "jobId": id, "status": "paused" })).into_response()
}

/// `POST /v1/train/jobs/{id}/resume` — resumes a paused training job immediately (`clade:DES-559`).
async fn resume_train_job(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(entry) = mgr.jobs.get(&id) else {
        return TrainApiError::not_found(format!("training job `{id}` not found")).into_response();
    };
    let Ok(mut guard) = entry.value().state.write() else {
        return TrainApiError::internal("job state lock poisoned".to_owned()).into_response();
    };
    if guard.status != "paused" {
        return TrainApiError::conflict(
            "invalid_job_state",
            format!("cannot resume job `{id}` in status `{}`", guard.status),
        )
        .into_response();
    }
    guard.status = "running".to_owned();
    guard.phase = "training".to_owned();
    guard.phase_detail = Some("Resumed training…".to_owned());
    entry.value().pause_ctrl.resume();
    let _ = entry.value().events.send(TrainJobEvent::Resumed);
    drop(guard);
    Json(serde_json::json!({ "jobId": id, "status": "running" })).into_response()
}

/// `GET /v1/train/jobs/{id}/events` — live SSE stream of [`TrainJobEvent`].
async fn train_job_events(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(entry) = mgr.jobs.get(&id) else {
        return TrainApiError::not_found(format!("training job `{id}` not found")).into_response();
    };
    let rx = entry.value().events.subscribe();
    let shutdown_rx = state.shutdown.subscribe();
    let event_stream = stream::unfold(
        (rx, shutdown_rx, false),
        |(mut rx, mut shutdown, done)| async move {
            if done {
                return None;
            }
            tokio::select! {
                _ = wait_shutdown_rx(&mut shutdown) => None,
                recv = rx.recv() => match recv {
                    Ok(ev) => {
                        let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_owned());
                        let is_done = matches!(ev, TrainJobEvent::Completed { .. });
                        let item = Ok::<Event, Infallible>(Event::default().data(data));
                        Some((item, (rx, shutdown, is_done)))
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        Some((Ok(Event::default().comment("lagged")), (rx, shutdown, false)))
                    }
                    Err(broadcast::error::RecvError::Closed) => None,
                }
            }
        },
    );
    Sse::new(event_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
        .into_response()
}

/// `POST /v1/train/sessions`
#[allow(clippy::cast_precision_loss)]
async fn create_session(
    State(state): State<TensaServerState>,
    Json(req): Json<CreateSessionRequest>,
) -> Response {
    // Reserve a GPU session slot atomically *before* validating/loading model weights so
    // concurrent requests can never oversubscribe GPU memory.
    let Ok(slot_permit) =
        Arc::clone(&crate::train_manager(&state).session_slots).try_acquire_owned()
    else {
        return TrainApiError::capacity(format!(
            "active training session limit ({}) reached; delete an existing session first",
            crate::train_manager(&state).config.max_sessions
        ))
        .into_response();
    };

    let quant = match parse_quant_mode(&req.quant, req.group_size) {
        Ok(q) => q,
        Err(e) => return e.into_response(),
    };
    let model_dir = match resolve_model_path_async(
        &req.model,
        &crate::train_manager(&state).config.allowed_model_roots,
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let resume_dir = match &req.resume_dir {
        Some(raw) => match resolve_output_dir(
            raw,
            "resumeDir",
            crate::train_manager(&state)
                .config
                .allowed_output_root
                .as_deref(),
            true,
        ) {
            Ok(p) => Some(p),
            Err(e) => return e.into_response(),
        },
        None => None,
    };

    let targets = if req.targets.is_empty() {
        LoraTarget::all()
    } else {
        req.targets.clone()
    };
    let alpha = req.alpha.unwrap_or((req.rank * 2) as f32);
    let lora_cfg = CausalLoraConfig {
        rank: req.rank,
        alpha,
        targets,
        layer_range: req.layer_range,
        weight_decay: req.weight_decay,
        grad_clip_norm: req.grad_clip_norm,
        lora_plus_b_lr_ratio: req.lora_plus,
        optimizer_8bit: req.optim_8bit,
        seed: req.seed,
        ..CausalLoraConfig::default()
    };
    if !lora_cfg.weight_decay.is_finite() || lora_cfg.weight_decay < 0.0 {
        return TrainApiError::bad_request("weightDecay must be finite and >= 0").into_response();
    }
    if !lora_cfg.grad_clip_norm.is_finite() {
        return TrainApiError::bad_request("gradClipNorm must be finite").into_response();
    }

    let session_id = format!("trn_{}", Uuid::new_v4().simple());
    let created_at_unix_s = now_unix_s();
    let reclaimed_inference = state.models.unload_all_idle().await;
    if reclaimed_inference > 0 {
        tracing::info!(
            reclaimed_inference,
            "unloaded idle inference models before creating interactive training session"
        );
    }
    let (cmd_tx, cmd_rx) = mpsc::channel(ACTOR_QUEUE_CAPACITY);
    let (event_tx, _event_rx) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
    let (init_tx, init_rx) = oneshot::channel();

    let sid_clone = session_id.clone();
    let model_path_str = model_dir.display().to_string();
    let model_path_for_handle = model_path_str.clone();
    let event_tx_clone = event_tx.clone();
    let seed = req.seed;

    let spawn_res = thread::Builder::new()
        .name(format!("tensa-train-{sid_clone}"))
        .spawn(move || {
            let init = (|| -> Result<SessionActorState<tensa::DefaultBackend>, TrainApiError> {
                let backend = Arc::new(
                    tensa::DefaultBackend::open()
                        .map_err(|e| TrainApiError::internal(format!("GPU init failed: {e}")))?,
                );
                let device_name = backend.device_name().to_owned();
                let model = Arc::new(CausalLmModel::load_with_quant(
                    Arc::clone(&backend),
                    &model_dir,
                    quant,
                )?);
                let mut trainer = CausalLoraTrainer::new(model, lora_cfg)?;
                let mut rng = SplitMix64::new(seed);
                if let Some(ref rdir) = resume_dir {
                    let meta = trainer.load_state(rdir)?;
                    rng = SplitMix64::from_state(meta.rng_state);
                }
                let actor = SessionActorState {
                    session_id: sid_clone,
                    model_path: model_path_str,
                    device_name,
                    created_at_unix_s,
                    trainer,
                    sampler: None,
                    snapshots: BTreeMap::new(),
                    rng,
                    accumulated_micro_batches: 0,
                    last_seq: None,
                    last_seq_cache: None,
                    events: event_tx_clone,
                };
                actor.emit(
                    "session_created",
                    serde_json::json!({
                        "modelPath": actor.model_path,
                        "trainableParams": actor.trainer.trainable_param_count(),
                    }),
                );
                Ok(actor)
            })();

            match init {
                Ok(actor) => {
                    let info = actor.info();
                    let _ = init_tx.send(Ok(info));
                    actor.run_loop(cmd_rx);
                }
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                }
            }
        });

    if let Err(err) = spawn_res {
        return TrainApiError::internal(format!("failed to spawn training worker thread: {err}"))
            .into_response();
    }

    match init_rx.await {
        Ok(Ok(info)) => {
            crate::train_manager(&state).sessions.insert(
                session_id,
                SessionHandle {
                    tx: cmd_tx,
                    events: event_tx,
                    model_path: model_path_for_handle,
                    _slot_permit: Arc::new(slot_permit),
                },
            );
            (StatusCode::CREATED, Json(info)).into_response()
        }
        Ok(Err(err)) => err.into_response(),
        Err(_) => TrainApiError::internal("training worker terminated during initialization")
            .into_response(),
    }
}

/// `GET /v1/train/sessions`
#[derive(Debug, Deserialize)]
struct ListRunsQuery {
    #[serde(default = "default_runs_limit")]
    limit: usize,
}

const fn default_runs_limit() -> usize {
    50
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct TrainRunHistoryRow {
    run_id: String,
    mode: String,
    target: String,
    model: String,
    quant: String,
    rank: usize,
    status: String,
    out_dir: String,
    metrics_json: String,
    started_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    finished_at: Option<i64>,
}

#[allow(clippy::disallowed_methods)]
fn train_runs_db_path() -> PathBuf {
    if let Some(custom) = std::env::var_os("TENSA_TRAIN_DB") {
        PathBuf::from(custom)
    } else {
        let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
        base.join("tensa").join("train_runs.db")
    }
}

#[allow(clippy::disallowed_methods)]
fn open_train_runs_db_rw() -> Option<rusqlite::Connection> {
    let path = train_runs_db_path();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    let conn = rusqlite::Connection::open(&path).ok()?;
    let _ = conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         CREATE TABLE IF NOT EXISTS train_runs (
             run_id TEXT PRIMARY KEY,
             mode TEXT NOT NULL,
             target TEXT NOT NULL,
             model TEXT NOT NULL,
             quant TEXT NOT NULL,
             rank INTEGER NOT NULL,
             status TEXT NOT NULL,
             out_dir TEXT NOT NULL,
             metrics_json TEXT NOT NULL,
             started_at INTEGER NOT NULL,
             finished_at INTEGER
         );
         CREATE INDEX IF NOT EXISTS idx_train_runs_started ON train_runs(started_at DESC);",
    );
    Some(conn)
}

fn record_train_run_start(
    run_id: &str,
    mode: &str,
    model: &str,
    quant: &str,
    rank: usize,
    out_dir: &FsPath,
) {
    let Some(conn) = open_train_runs_db_rw() else {
        return;
    };
    let started_at = i64::try_from(now_unix_s()).unwrap_or(0);
    let rank_i64 = i64::try_from(rank).unwrap_or(0);
    let _ = conn.execute(
        "INSERT OR REPLACE INTO train_runs
         (run_id, mode, target, model, quant, rank, status, out_dir, metrics_json, started_at, \
         finished_at)
         VALUES (?1, ?2, 'local', ?3, ?4, ?5, 'running', ?6, '{}', ?7, NULL)",
        rusqlite::params![
            run_id,
            mode,
            model,
            quant,
            rank_i64,
            out_dir.display().to_string(),
            started_at
        ],
    );
}

fn record_train_run_finish(run_id: &str, status: &str, metrics: &serde_json::Value) {
    let Some(conn) = open_train_runs_db_rw() else {
        return;
    };
    let finished_at = i64::try_from(now_unix_s()).unwrap_or(0);
    let metrics_str = serde_json::to_string(metrics).unwrap_or_else(|_| "{}".to_owned());
    let _ = conn.execute(
        "UPDATE train_runs SET status = ?1, metrics_json = ?2, finished_at = ?3 WHERE run_id = ?4",
        rusqlite::params![status, metrics_str, finished_at, run_id],
    );
}

#[allow(
    clippy::disallowed_methods,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
fn run_studio_dpo_job(
    model: Arc<CausalLmModel<tensa::DefaultBackend>>,
    data_file: &FsPath,
    eval_file: Option<&FsPath>,
    out_dir: &FsPath,
    model_label: &str,
    quant_label: &str,
    cfg: &SftJobConfig,
    max_seq_len: usize,
    eos: Option<u32>,
    started: Instant,
    state_arc: &Arc<RwLock<TrainJobInfo>>,
    events_tx: &broadcast::Sender<TrainJobEvent>,
    cancel_flag: &AtomicBool,
    pause_ctrl: &PauseControl,
) -> Result<SftJobReport, String> {
    let mut pairs = load_dpo_dataset(
        data_file,
        model.tokenizer(),
        model.chat_template(),
        eos,
        max_seq_len,
    )
    .map_err(|e| format!("DPO dataset load failed: {e}"))?;
    let val_pairs = if let Some(ev_path) = eval_file {
        load_dpo_dataset(
            ev_path,
            model.tokenizer(),
            model.chat_template(),
            eos,
            max_seq_len,
        )
        .map_err(|e| format!("DPO eval dataset load failed: {e}"))?
    } else if pairs.len() >= 10 {
        let val_n = (pairs.len() / 10).max(1);
        pairs.split_off(pairs.len() - val_n)
    } else {
        Vec::new()
    };
    let parsed_targets = LoraTarget::parse_spec(&cfg.targets).map_err(|e| e.to_string())?;
    let mut trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: cfg.rank,
            alpha: cfg.alpha,
            targets: parsed_targets,
            weight_decay: cfg.weight_decay,
            lora_plus_b_lr_ratio: cfg.lora_plus,
            optimizer_8bit: cfg.optim_8bit,
            seed: cfg.seed,
            ..CausalLoraConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let mut ref_snap = None;
    if let Some(ref init_dir) = cfg.init_adapter {
        trainer
            .load_peft(init_dir)
            .map_err(|e| format!("failed to load init_adapter: {e}"))?;
        ref_snap = trainer.snapshot().ok();
    }

    let eval_sampling = SamplingParams {
        max_new_tokens: 64,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: model.config().eos_token_ids.clone(),
    };
    let compare_src = if !val_pairs.is_empty() {
        &val_pairs
    } else {
        &pairs
    };
    let compare_k = cfg.compare_samples.min(3).min(compare_src.len());
    let mut compare_prompts: Vec<(Vec<u32>, String, String, String)> =
        Vec::with_capacity(compare_k);
    let mut sampler = if compare_k > 0 {
        let max_p = compare_src
            .iter()
            .take(compare_k)
            .map(|p| p.chosen.input_ids.len())
            .max()
            .unwrap_or(64);
        let mut smp = CausalSampler::allocate(
            model.dev.as_ref(),
            model.config(),
            (max_p + eval_sampling.max_new_tokens + 16).max(256),
        )
        .map_err(|e| e.to_string())?;
        let mut base_rng = SplitMix64::new(cfg.seed ^ 0xD00D);
        for pair in compare_src.iter().take(compare_k) {
            if let Some(first_sup) = pair
                .chosen
                .targets
                .iter()
                .position(|&t| t != CCE_IGNORE_INDEX)
            {
                let p_end = (first_sup + 1).min(pair.chosen.input_ids.len());
                let p_ids = pair.chosen.input_ids[..p_end].to_vec();
                let exp_ids: Vec<u32> = pair.chosen.targets[first_sup..]
                    .iter()
                    .copied()
                    .filter(|&t| t != CCE_IGNORE_INDEX)
                    .collect();
                let p_txt = model.tokenizer().decode(&p_ids, true).unwrap_or_default();
                let e_txt = model.tokenizer().decode(&exp_ids, true).unwrap_or_default();
                let base_roll = smp
                    .generate_rollout(&mut trainer, &p_ids, &eval_sampling, false, &mut base_rng)
                    .map_err(|e| e.to_string())?;
                let base_txt = model
                    .tokenizer()
                    .decode(&base_roll.completion_ids, true)
                    .unwrap_or_default();
                compare_prompts.push((p_ids, p_txt, e_txt, base_txt));
            }
        }
        Some(smp)
    } else {
        None
    };

    let batch_size = cfg.batch_size.clamp(1, 4);
    let total_steps = pairs.len().div_ceil(batch_size) * cfg.epochs;
    let metrics_writer = MetricsWriter::create(out_dir).ok();
    let mut watchdog = RlCollapseMonitor::new(0);
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    let mut initial_loss = None;
    let mut last_loss = 0.0_f64;
    let mut initial_val_nll = None;
    let mut best_val_nll: Option<f64> = None;
    let mut best_snap: Option<LoraAdapterSnapshot> = None;
    let mut stale_epochs = 0_usize;
    let mut early_stopped = false;
    let mut cancelled = false;
    let mut epochs_completed = 0_usize;

    let _ = events_tx.send(TrainJobEvent::Started {
        model_type: model.config().model_type.clone(),
        train_examples: pairs.len(),
        val_examples: val_pairs.len(),
        total_steps,
        epochs: cfg.epochs,
        rank: cfg.rank,
    });
    if let Ok(mut g) = state_arc.write() {
        g.phase = "training".to_owned();
        g.phase_detail = Some(format!(
            "DPO alignment: {} train / {} val pairs",
            pairs.len(),
            val_pairs.len()
        ));
    }

    for epoch in 0..cfg.epochs {
        if pause_ctrl.wait_if_paused(cancel_flag) {
            cancelled = true;
            break;
        }
        let mut rng = SplitMix64::new(cfg.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut order);
        for chunk in order.chunks(batch_size) {
            if pause_ctrl.wait_if_paused(cancel_flag) {
                cancelled = true;
                break;
            }
            let refs: Vec<_> = chunk.iter().filter_map(|&i| pairs.get(i)).collect();
            let st = dpo_step_batch_with_ref(&mut trainer, &refs, 0.1, cfg.lr, ref_snap.as_ref())
                .map_err(|e| e.to_string())?;
            if initial_loss.is_none() {
                initial_loss = Some(st.mean_loss);
            }
            last_loss = st.mean_loss;
            let warnings = watchdog.check_dpo(st.mean_margin);
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(st.optim.step, epoch + 1, "dpo");
                rec.nll = Some(st.mean_loss);
                rec.lr = Some(st.optim.lr);
                rec.grad_norm = Some(f64::from(st.optim.grad_norm));
                rec.reward_margin = Some(st.mean_margin);
                rec.warnings = warnings;
                let _ = mw.append(&rec);
            }
            let progress = ((st.optim.step as f64) / (total_steps.max(1) as f64)).clamp(0.0, 1.0);
            let elapsed = started.elapsed().as_secs_f64();
            if let Ok(mut g) = state_arc.write() {
                g.current_epoch = epoch + 1;
                g.step = st.optim.step;
                g.total_steps = total_steps;
                g.progress = progress;
                g.train_nll = Some(st.mean_loss);
                g.elapsed_secs = Some(elapsed);
                g.eta_secs = if progress > 0.02 && progress < 1.0 {
                    Some((elapsed * (1.0 - progress) / progress).max(0.0))
                } else {
                    Some(0.0)
                };
            }
            let _ = events_tx.send(TrainJobEvent::Step {
                epoch: epoch + 1,
                epochs: cfg.epochs,
                step: st.optim.step,
                total_steps,
                progress,
                lr: st.optim.lr,
                train_nll: st.mean_loss,
                grad_norm: f64::from(st.optim.grad_norm),
                tok_per_sec: 0.0,
            });
        }
        if cancelled {
            break;
        }
        epochs_completed = epoch + 1;

        if !val_pairs.is_empty() {
            let val_st =
                eval_dpo_dataset_with_ref(&mut trainer, &val_pairs, 0.1, ref_snap.as_ref())
                    .map_err(|e| e.to_string())?;
            let val_loss = val_st.mean_loss;
            if initial_val_nll.is_none() {
                initial_val_nll = Some(val_loss);
            }
            let improved = best_val_nll.is_none_or(|b| val_loss + 1e-4 < b);
            if improved {
                best_val_nll = Some(val_loss);
                best_snap = trainer.snapshot().ok();
                stale_epochs = 0;
            } else {
                stale_epochs += 1;
            }
            if cfg.early_stop_patience > 0 && stale_epochs >= cfg.early_stop_patience {
                early_stopped = true;
            }
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(trainer.step(), epoch + 1, "eval");
                rec.nll = Some(val_loss);
                rec.reward_margin = Some(val_st.mean_margin);
                let _ = mw.append(&rec);
            }
            if let Ok(mut g) = state_arc.write() {
                g.val_nll = Some(val_loss);
                g.best_val_nll = best_val_nll;
            }
            let _ = events_tx.send(TrainJobEvent::Eval {
                epoch: epoch + 1,
                epochs: cfg.epochs,
                step: trainer.step(),
                val_nll: val_loss,
                best_val_nll: best_val_nll.unwrap_or(val_loss),
                improved,
                early_stopped,
            });
            if early_stopped {
                break;
            }
        }
    }

    if let Some(ref snap) = best_snap {
        trainer.restore_snapshot(snap).map_err(|e| e.to_string())?;
    }

    let mut comparisons = Vec::with_capacity(compare_prompts.len());
    if let Some(ref mut smp) = sampler {
        if let Ok(mut g) = state_arc.write() {
            g.phase = "evaluating".to_owned();
            g.phase_detail = Some("Generating Before vs After DPO samples…".to_owned());
        }
        let mut eval_rng = SplitMix64::new(cfg.seed ^ 0xBEEF);
        for (p_ids, prompt, expected, base_output) in compare_prompts {
            let tuned_roll = smp
                .generate_rollout(&mut trainer, &p_ids, &eval_sampling, true, &mut eval_rng)
                .map_err(|e| e.to_string())?;
            let tuned_output = model
                .tokenizer()
                .decode(&tuned_roll.completion_ids, true)
                .unwrap_or_default();
            comparisons.push(BeforeAfterSample {
                prompt,
                expected,
                base_output,
                tuned_output,
            });
        }
        if !comparisons.is_empty() {
            let _ = events_tx.send(TrainJobEvent::Comparison {
                samples: comparisons.clone(),
            });
        }
    }

    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    trainer
        .export_peft(out_dir, "studio-dpo")
        .map_err(|e| e.to_string())?;
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }
    let elapsed_secs = started.elapsed().as_secs_f64();
    let report = SftJobReport {
        model_type: model.config().model_type.clone(),
        out_dir: out_dir.display().to_string(),
        train_examples: pairs.len(),
        val_examples: val_pairs.len(),
        steps_completed: trainer.step(),
        epochs_completed,
        early_stopped,
        cancelled,
        initial_train_nll: initial_loss.unwrap_or(last_loss),
        final_train_nll: last_loss,
        initial_val_nll,
        best_val_nll,
        elapsed_secs,
        comparisons: comparisons.clone(),
    };
    let _ = std::fs::write(
        out_dir.join("eval_report.json"),
        serde_json::to_vec_pretty(&report).unwrap_or_default(),
    );
    let _ = write_model_card(
        out_dir,
        &ModelCardSpec {
            mode: "dpo".to_owned(),
            base_model: model_label.to_owned(),
            quant: quant_label.to_owned(),
            rank: cfg.rank,
            alpha: cfg.alpha,
            epochs: epochs_completed,
            steps: trainer.step(),
            lr: cfg.lr,
            train_examples: pairs.len(),
            val_examples: val_pairs.len(),
            initial_loss: initial_loss.unwrap_or(last_loss),
            final_loss: last_loss,
            best_val_nll,
            elapsed_secs,
            comparisons: comparisons.clone(),
        },
    );
    let _ = events_tx.send(TrainJobEvent::Completed {
        out_dir: report.out_dir.clone(),
        final_train_nll: last_loss,
        best_val_nll,
        elapsed_secs,
        comparisons,
    });
    Ok(report)
}

#[allow(
    clippy::disallowed_methods,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
fn run_studio_grpo_job(
    model: Arc<CausalLmModel<tensa::DefaultBackend>>,
    data_file: &FsPath,
    eval_file: Option<&FsPath>,
    out_dir: &FsPath,
    model_label: &str,
    quant_label: &str,
    cfg: &SftJobConfig,
    max_seq_len: usize,
    reward_spec: Option<&str>,
    started: Instant,
    state_arc: &Arc<RwLock<TrainJobInfo>>,
    events_tx: &broadcast::Sender<TrainJobEvent>,
    cancel_flag: &AtomicBool,
    pause_ctrl: &PauseControl,
) -> Result<SftJobReport, String> {
    let mut prompts = load_grpo_dataset(
        data_file,
        model.tokenizer(),
        model.chat_template(),
        max_seq_len.min(256),
    )
    .map_err(|e| format!("GRPO dataset load failed: {e}"))?;
    let val_prompts = if let Some(ev_path) = eval_file {
        load_grpo_dataset(
            ev_path,
            model.tokenizer(),
            model.chat_template(),
            max_seq_len.min(256),
        )
        .map_err(|e| format!("GRPO eval dataset load failed: {e}"))?
    } else if prompts.len() >= 10 {
        let val_n = (prompts.len() / 10).max(1);
        prompts.split_off(prompts.len() - val_n)
    } else {
        Vec::new()
    };
    let verifier = RewardVerifier::from_spec(reward_spec.unwrap_or("exact"), 5000)
        .map_err(|e| format!("invalid reward spec: {e}"))?;
    let parsed_targets = LoraTarget::parse_spec(&cfg.targets).map_err(|e| e.to_string())?;
    let mut lora_tr = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: cfg.rank,
            alpha: cfg.alpha,
            targets: parsed_targets,
            weight_decay: cfg.weight_decay,
            lora_plus_b_lr_ratio: cfg.lora_plus,
            optimizer_8bit: cfg.optim_8bit,
            seed: cfg.seed,
            ..CausalLoraConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let mut ref_snap = None;
    if let Some(ref init_dir) = cfg.init_adapter {
        lora_tr
            .load_peft(init_dir)
            .map_err(|e| format!("failed to load init_adapter: {e}"))?;
        ref_snap = lora_tr.snapshot().ok();
    }
    let max_new_tokens = 48_usize;
    let mut grpo = GenerativeGrpoTrainer::new(
        lora_tr,
        GenerativeGrpoConfig {
            group_size: 4,
            advantage_mode: AdvantageMode::Rloo,
            kl_coef: 0.04,
            ppo_epochs: 1,
            sampling: SamplingParams {
                max_new_tokens,
                temperature: 0.9,
                top_k: 0,
                top_p: 0.95,
                stop_token_ids: model.config().eos_token_ids.clone(),
            },
            seed: cfg.seed,
            ..GenerativeGrpoConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    if let Some(snap) = ref_snap {
        grpo.set_ref_snapshot(Some(snap));
    }

    let eval_sampling = SamplingParams {
        max_new_tokens,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: model.config().eos_token_ids.clone(),
    };
    let compare_src = if !val_prompts.is_empty() {
        &val_prompts
    } else {
        &prompts
    };
    let compare_k = cfg.compare_samples.min(3).min(compare_src.len());
    let mut compare_prompts: Vec<(Vec<u32>, String, String, String)> =
        Vec::with_capacity(compare_k);
    let mut sampler = if compare_k > 0 {
        let max_p = compare_src
            .iter()
            .take(compare_k)
            .map(|p| p.prompt_ids.len())
            .max()
            .unwrap_or(64);
        let mut smp = CausalSampler::allocate(
            model.dev.as_ref(),
            model.config(),
            (max_p + max_new_tokens + 16).max(256),
        )
        .map_err(|e| e.to_string())?;
        let mut base_rng = SplitMix64::new(cfg.seed ^ 0xD00D);
        for item in compare_src.iter().take(compare_k) {
            let base_roll = smp
                .generate_rollout(
                    grpo.trainer_mut(),
                    &item.prompt_ids,
                    &eval_sampling,
                    false,
                    &mut base_rng,
                )
                .map_err(|e| e.to_string())?;
            let base_txt = model
                .tokenizer()
                .decode(&base_roll.completion_ids, true)
                .unwrap_or_default();
            compare_prompts.push((
                item.prompt_ids.clone(),
                item.prompt.clone(),
                item.answer.clone(),
                base_txt,
            ));
        }
        Some(smp)
    } else {
        None
    };

    let batch_size = cfg.batch_size.clamp(1, 2);
    let total_steps = prompts.len().div_ceil(batch_size) * cfg.epochs;
    let metrics_writer = MetricsWriter::create(out_dir).ok();
    let mut watchdog = RlCollapseMonitor::new(max_new_tokens);
    let mut order: Vec<usize> = (0..prompts.len()).collect();
    let mut initial_loss = None;
    let mut last_loss = 0.0_f64;
    let mut initial_val_err = None;
    let mut best_val_err: Option<f64> = None;
    let mut best_snap: Option<LoraAdapterSnapshot> = None;
    let mut stale_epochs = 0_usize;
    let mut early_stopped = false;
    let mut cancelled = false;
    let mut epochs_completed = 0_usize;

    let _ = events_tx.send(TrainJobEvent::Started {
        model_type: model.config().model_type.clone(),
        train_examples: prompts.len(),
        val_examples: val_prompts.len(),
        total_steps,
        epochs: cfg.epochs,
        rank: cfg.rank,
    });
    if let Ok(mut g) = state_arc.write() {
        g.phase = "training".to_owned();
        g.phase_detail = Some(format!(
            "GRPO/RLOO optimization: {} train / {} val prompts",
            prompts.len(),
            val_prompts.len()
        ));
    }

    for epoch in 0..cfg.epochs {
        if pause_ctrl.wait_if_paused(cancel_flag) {
            cancelled = true;
            break;
        }
        let mut rng = SplitMix64::new(cfg.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut order);
        for chunk in order.chunks(batch_size) {
            if pause_ctrl.wait_if_paused(cancel_flag) {
                cancelled = true;
                break;
            }
            let p_slices: Vec<&[u32]> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.prompt_ids.as_slice())
                .collect();
            let p_texts: Vec<&str> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.prompt.as_str())
                .collect();
            let answers: Vec<&str> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.answer.as_str())
                .collect();
            let tok_ref = Arc::clone(&model);
            let st = grpo
                .step_batch(&p_slices, cfg.lr, |pi, comp_ids| {
                    let decoded = tok_ref
                        .tokenizer()
                        .decode(comp_ids, true)
                        .unwrap_or_default();
                    let p_txt = p_texts.get(pi).copied().unwrap_or("");
                    let ans = answers.get(pi).copied().unwrap_or("");
                    verifier.score(p_txt, &decoded, ans).unwrap_or(0.0) as f32
                })
                .map_err(|e| e.to_string())?;
            if initial_loss.is_none() {
                initial_loss = Some(st.mean_loss);
            }
            last_loss = st.mean_loss;
            let warnings = watchdog.check_grpo(st.mean_kl, st.mean_entropy, st.mean_completion_len);
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(st.optim.step, epoch + 1, "grpo");
                rec.nll = Some(st.mean_loss);
                rec.lr = Some(st.optim.lr);
                rec.grad_norm = Some(f64::from(st.optim.grad_norm));
                rec.reward_mean = Some(st.mean_reward);
                rec.kl = Some(st.mean_kl);
                rec.entropy = Some(st.mean_entropy);
                rec.mean_gen_len = Some(st.mean_completion_len);
                rec.warnings = warnings;
                let _ = mw.append(&rec);
            }
            let progress = ((st.optim.step as f64) / (total_steps.max(1) as f64)).clamp(0.0, 1.0);
            let elapsed = started.elapsed().as_secs_f64();
            if let Ok(mut g) = state_arc.write() {
                g.current_epoch = epoch + 1;
                g.step = st.optim.step;
                g.total_steps = total_steps;
                g.progress = progress;
                g.train_nll = Some(st.mean_loss);
                g.elapsed_secs = Some(elapsed);
                g.eta_secs = if progress > 0.02 && progress < 1.0 {
                    Some((elapsed * (1.0 - progress) / progress).max(0.0))
                } else {
                    Some(0.0)
                };
            }
            let _ = events_tx.send(TrainJobEvent::Step {
                epoch: epoch + 1,
                epochs: cfg.epochs,
                step: st.optim.step,
                total_steps,
                progress,
                lr: st.optim.lr,
                train_nll: st.mean_loss,
                grad_norm: f64::from(st.optim.grad_norm),
                tok_per_sec: 0.0,
            });
        }
        if cancelled {
            break;
        }
        epochs_completed = epoch + 1;

        if !val_prompts.is_empty() {
            let vp_slices: Vec<&[u32]> = val_prompts
                .iter()
                .map(|p| p.prompt_ids.as_slice())
                .collect();
            let tok_ref = Arc::clone(&model);
            let ev = grpo
                .eval_prompts(&vp_slices, |pi, comp_ids| {
                    let decoded = tok_ref
                        .tokenizer()
                        .decode(comp_ids, true)
                        .unwrap_or_default();
                    let p_txt = val_prompts.get(pi).map_or("", |p| p.prompt.as_str());
                    let ans = val_prompts.get(pi).map_or("", |p| p.answer.as_str());
                    verifier.score(p_txt, &decoded, ans).unwrap_or(0.0) as f32
                })
                .map_err(|e| e.to_string())?;
            // Track `1 - mean_reward` (lower is better) so Studio's validation error chart &
            // plain-English diagnosis work identically for SFT, DPO, and GRPO.
            let val_err = (1.0 - ev.mean_reward).max(0.0);
            if initial_val_err.is_none() {
                initial_val_err = Some(val_err);
            }
            let improved = best_val_err.is_none_or(|b| val_err + 1e-4 < b);
            if improved {
                best_val_err = Some(val_err);
                best_snap = grpo.trainer().snapshot().ok();
                stale_epochs = 0;
            } else {
                stale_epochs += 1;
            }
            if cfg.early_stop_patience > 0 && stale_epochs >= cfg.early_stop_patience {
                early_stopped = true;
            }
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(grpo.trainer().step(), epoch + 1, "eval");
                rec.nll = Some(val_err);
                rec.reward_mean = Some(ev.mean_reward);
                let _ = mw.append(&rec);
            }
            if let Ok(mut g) = state_arc.write() {
                g.val_nll = Some(val_err);
                g.best_val_nll = best_val_err;
            }
            let _ = events_tx.send(TrainJobEvent::Eval {
                epoch: epoch + 1,
                epochs: cfg.epochs,
                step: grpo.trainer().step(),
                val_nll: val_err,
                best_val_nll: best_val_err.unwrap_or(val_err),
                improved,
                early_stopped,
            });
            if early_stopped {
                break;
            }
        }
    }

    if let Some(ref snap) = best_snap {
        grpo.trainer_mut()
            .restore_snapshot(snap)
            .map_err(|e| e.to_string())?;
    }

    let mut comparisons = Vec::with_capacity(compare_prompts.len());
    if let Some(ref mut smp) = sampler {
        if let Ok(mut g) = state_arc.write() {
            g.phase = "evaluating".to_owned();
            g.phase_detail = Some("Generating Before vs After GRPO samples…".to_owned());
        }
        let mut eval_rng = SplitMix64::new(cfg.seed ^ 0xBEEF);
        for (p_ids, prompt, expected, base_output) in compare_prompts {
            let tuned_roll = smp
                .generate_rollout(
                    grpo.trainer_mut(),
                    &p_ids,
                    &eval_sampling,
                    true,
                    &mut eval_rng,
                )
                .map_err(|e| e.to_string())?;
            let tuned_output = model
                .tokenizer()
                .decode(&tuned_roll.completion_ids, true)
                .unwrap_or_default();
            comparisons.push(BeforeAfterSample {
                prompt,
                expected,
                base_output,
                tuned_output,
            });
        }
        if !comparisons.is_empty() {
            let _ = events_tx.send(TrainJobEvent::Comparison {
                samples: comparisons.clone(),
            });
        }
    }

    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    grpo.trainer()
        .export_peft(out_dir, "studio-grpo")
        .map_err(|e| e.to_string())?;
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }
    let elapsed_secs = started.elapsed().as_secs_f64();
    let report = SftJobReport {
        model_type: model.config().model_type.clone(),
        out_dir: out_dir.display().to_string(),
        train_examples: prompts.len(),
        val_examples: val_prompts.len(),
        steps_completed: grpo.trainer().step(),
        epochs_completed,
        early_stopped,
        cancelled,
        initial_train_nll: initial_loss.unwrap_or(last_loss),
        final_train_nll: last_loss,
        initial_val_nll: initial_val_err,
        best_val_nll: best_val_err,
        elapsed_secs,
        comparisons: comparisons.clone(),
    };
    let _ = std::fs::write(
        out_dir.join("eval_report.json"),
        serde_json::to_vec_pretty(&report).unwrap_or_default(),
    );
    let _ = write_model_card(
        out_dir,
        &ModelCardSpec {
            mode: "grpo".to_owned(),
            base_model: model_label.to_owned(),
            quant: quant_label.to_owned(),
            rank: cfg.rank,
            alpha: cfg.alpha,
            epochs: epochs_completed,
            steps: grpo.trainer().step(),
            lr: cfg.lr,
            train_examples: prompts.len(),
            val_examples: val_prompts.len(),
            initial_loss: initial_loss.unwrap_or(last_loss),
            final_loss: last_loss,
            best_val_nll: best_val_err,
            elapsed_secs,
            comparisons: comparisons.clone(),
        },
    );
    let _ = events_tx.send(TrainJobEvent::Completed {
        out_dir: report.out_dir.clone(),
        final_train_nll: last_loss,
        best_val_nll: best_val_err,
        elapsed_secs,
        comparisons,
    });
    Ok(report)
}

#[allow(clippy::disallowed_methods)]
fn read_train_runs_sync(limit: usize) -> Result<Vec<TrainRunHistoryRow>, String> {
    let path = train_runs_db_path();
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let conn = rusqlite::Connection::open_with_flags(
        &path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(|e| format!("failed to open train_runs.db: {e}"))?;
    let cap = i64::try_from(limit.clamp(1, 200)).unwrap_or(50);
    let mut stmt = match conn.prepare(
        "SELECT run_id, mode, target, model, quant, rank, status, out_dir,
                metrics_json, started_at, finished_at
         FROM train_runs
         ORDER BY started_at DESC
         LIMIT ?1",
    ) {
        Ok(s) => s,
        Err(_) => return Ok(Vec::new()),
    };
    let rows = stmt
        .query_map(rusqlite::params![cap], |row| {
            let rank_raw: i64 = row.get(5)?;
            Ok(TrainRunHistoryRow {
                run_id: row.get(0)?,
                mode: row.get(1)?,
                target: row.get(2)?,
                model: row.get(3)?,
                quant: row.get(4)?,
                rank: usize::try_from(rank_raw).unwrap_or(0),
                status: row.get(6)?,
                out_dir: row.get(7)?,
                metrics_json: row.get(8)?,
                started_at: row.get(9)?,
                finished_at: row.get(10)?,
            })
        })
        .map_err(|e| format!("failed to query train_runs: {e}"))?;
    let mut out = Vec::new();
    for item in rows {
        out.push(item.map_err(|e| format!("failed to decode train_runs row: {e}"))?);
    }
    Ok(out)
}

async fn list_train_runs(Query(q): Query<ListRunsQuery>) -> Response {
    let limit = q.limit.clamp(1, 200);
    match tokio::task::spawn_blocking(move || read_train_runs_sync(limit)).await {
        Ok(Ok(runs)) => (StatusCode::OK, Json(serde_json::json!({ "runs": runs }))).into_response(),
        Ok(Err(err)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "train_runs_error", err),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "train_runs_error",
            format!("history task panicked: {err}"),
        ),
    }
}

async fn list_sessions(State(state): State<TensaServerState>) -> Response {
    let handles: Vec<(String, SessionHandle)> = crate::train_manager(&state)
        .sessions
        .iter()
        .map(|e| (e.key().clone(), e.value().clone()))
        .collect();
    let mut infos = Vec::with_capacity(handles.len());
    for (_id, handle) in handles {
        if let Ok(info) = handle.call(|reply| TrainCommand::Info { reply }).await {
            infos.push(info);
        }
    }
    infos.sort_by_key(|i| i.created_at_unix_s);
    Json(serde_json::json!({
        "sessions": infos,
        "maxSessions": crate::train_manager(&state).config.max_sessions,
    }))
    .into_response()
}

/// `GET /v1/train/sessions/{id}`
async fn get_session(State(state): State<TensaServerState>, Path(id): Path<String>) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle.call(|reply| TrainCommand::Info { reply }).await {
        Ok(info) => Json(info).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `DELETE /v1/train/sessions/{id}`
async fn delete_session(State(state): State<TensaServerState>, Path(id): Path<String>) -> Response {
    if let Err(e) = validate_identifier(&id, "session id") {
        return e.into_response();
    }
    let Some((_, handle)) = crate::train_manager(&state).sessions.remove(&id) else {
        return TrainApiError::not_found(format!("training session `{id}` not found"))
            .into_response();
    };
    handle.shutdown().await;
    Json(serde_json::json!({
        "deleted": true,
        "sessionId": id,
    }))
    .into_response()
}

/// `GET /v1/train/sessions/{id}/events`
async fn session_events(State(state): State<TensaServerState>, Path(id): Path<String>) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    let rx = handle.events.subscribe();
    let shutdown_rx = state.shutdown.subscribe();

    let event_stream = stream::unfold((rx, shutdown_rx), |(mut rx, mut shutdown_rx)| async move {
        tokio::select! {
            () = wait_shutdown_rx(&mut shutdown_rx) => None,
            res = rx.recv() => match res {
                Ok(ev) => {
                    let payload = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_owned());
                    let sse_ev = Event::default().event(ev.kind).data(payload);
                    Some((Ok::<Event, Infallible>(sse_ev), (rx, shutdown_rx)))
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    let sse_ev = Event::default().event("lagged").data("{}");
                    Some((Ok::<Event, Infallible>(sse_ev), (rx, shutdown_rx)))
                }
                Err(broadcast::error::RecvError::Closed) => None,
            }
        }
    });

    Sse::new(event_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

/// `POST /v1/train/sessions/{id}/forward`
async fn session_forward(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<ForwardRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::Forward { req, reply })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/forward_backward`
async fn session_forward_backward(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<ForwardBackwardRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::ForwardBackward { req, reply })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/optim_step`
async fn session_optim_step(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<OptimStepRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::OptimStep { req, reply })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/sample`
async fn session_sample(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<SampleRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::Sample { req, reply })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/snapshot`
async fn session_snapshot(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<SnapshotRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::Snapshot {
            name: req.name,
            reply,
        })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/restore`
async fn session_restore(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<RestoreSnapshotRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::RestoreSnapshot {
            name: req.name,
            reply,
        })
        .await
    {
        Ok(info) => Json(info).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `DELETE /v1/train/sessions/{id}/snapshots/{name}`
async fn session_delete_snapshot(
    State(state): State<TensaServerState>,
    Path((id, name)): Path<(String, String)>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::DeleteSnapshot { name, reply })
        .await
    {
        Ok(info) => Json(info).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/save_state`
async fn session_save_state(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<SaveStateRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    let out_dir = match resolve_output_dir(
        &req.out_dir,
        "outDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        false,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::SaveState {
            out_dir,
            epoch: req.epoch,
            data_cursor: req.data_cursor,
            reply,
        })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/load_state`
async fn session_load_state(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<LoadStateRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    let ckpt_dir = match resolve_output_dir(
        &req.checkpoint_dir,
        "checkpointDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        true,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::LoadState {
            checkpoint_dir: ckpt_dir,
            reply,
        })
        .await
    {
        Ok(info) => Json(info).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/export`
async fn session_export(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<ExportPeftRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    let out_dir = match resolve_output_dir(
        &req.out_dir,
        "outDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        false,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let digest = req.prompt_digest.unwrap_or_else(|| {
        blake3::hash(handle.model_path.as_bytes())
            .to_hex()
            .to_string()
    });
    match handle
        .call(|reply| TrainCommand::ExportPeft {
            out_dir,
            prompt_digest: digest,
            reply,
        })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

// ---------------------------------------------------------------------------
// Guided Studio Endpoints: Presets, Dataset Preview, Side-by-Side Compare, Push
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct TrainPresetInfo {
    id: &'static str,
    repo_id: &'static str,
    label: &'static str,
    params: &'static str,
    approx_vram_q4_gib: f32,
    approx_download_gib: f32,
    recommended: bool,
    cached: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    cached_path: Option<String>,
    summary: &'static str,
}

#[allow(clippy::disallowed_methods)]
fn find_cached_hf_snapshot(repo_id: &str) -> Option<PathBuf> {
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        })?;
    let snapshots = hub
        .join(format!("models--{}", repo_id.replace('/', "--")))
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir() && p.join("config.json").is_file() && p.join("tokenizer.json").is_file()
        })
        .collect();
    dirs.sort();
    dirs.pop()
}

struct PresetSpec {
    id: &'static str,
    repo_id: &'static str,
    label: &'static str,
    params: &'static str,
    vram_q4_gib: f32,
    download_gib: f32,
    recommended: bool,
    summary: &'static str,
}

/// `GET /v1/train/presets` — lists curated single-GPU Causal LM presets with live local cache
/// detection so Studio users pick models by card instead of typing raw filesystem paths.
async fn list_train_presets() -> Response {
    const SPECS: &[PresetSpec] = &[
        PresetSpec {
            id: "qwen3-1.7b",
            repo_id: "Qwen/Qwen3-1.7B",
            label: "Qwen3 1.7B",
            params: "1.7B",
            vram_q4_gib: 1.7,
            download_gib: 3.4,
            recommended: true,
            summary: "Best all-around balance of speed and accuracy for JSON extraction, \
                      classification, and domain tone.",
        },
        PresetSpec {
            id: "qwen3-0.6b",
            repo_id: "Qwen/Qwen3-0.6B",
            label: "Qwen3 0.6B",
            params: "0.6B",
            vram_q4_gib: 0.9,
            download_gib: 1.2,
            recommended: false,
            summary: "Fastest iteration on 8–16 GiB laptops; ideal for formatting, routing, and \
                      quick experiments.",
        },
        PresetSpec {
            id: "deepseek-r1-1.5b",
            repo_id: "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            label: "DeepSeek-R1 1.5B",
            params: "1.5B",
            vram_q4_gib: 1.6,
            download_gib: 3.1,
            recommended: false,
            summary: "Strong reasoning & step-by-step problem solving on a single GPU.",
        },
        PresetSpec {
            id: "qwen2.5-0.5b",
            repo_id: "Qwen/Qwen2.5-0.5B-Instruct",
            label: "Qwen2.5 0.5B Instruct",
            params: "0.5B",
            vram_q4_gib: 0.8,
            download_gib: 1.0,
            recommended: false,
            summary: "Ultra-lightweight instruction model for latency-sensitive edge tasks.",
        },
        PresetSpec {
            id: "gemma-3-1b",
            repo_id: "google/gemma-3-1b-it",
            label: "Gemma 3 1B",
            params: "1B",
            vram_q4_gib: 1.3,
            download_gib: 2.1,
            recommended: false,
            summary: "Google Gemma 3 compact instruction model (GeGLU, 4-norm).",
        },
        PresetSpec {
            id: "llama3-1b",
            repo_id: "meta-llama/Llama-3.2-1B-Instruct",
            label: "Llama 3.2 1B",
            params: "1.2B",
            vram_q4_gib: 1.4,
            download_gib: 2.5,
            recommended: false,
            summary: "Meta Llama 3.2 compact instruct backbone (requires HF gated access).",
        },
        PresetSpec {
            id: "gemma-2-2b",
            repo_id: "google/gemma-2-2b-it",
            label: "Gemma 2 2B",
            params: "2.6B",
            vram_q4_gib: 2.6,
            download_gib: 5.2,
            recommended: false,
            summary: "Higher-capacity Gemma 2 model for richer writing and multi-step \
                      instructions.",
        },
        PresetSpec {
            id: "gemma-3-4b",
            repo_id: "google/gemma-3-4b-it",
            label: "Gemma 3 4B",
            params: "4B",
            vram_q4_gib: 3.8,
            download_gib: 8.0,
            recommended: false,
            summary: "Strongest single-GPU preset for complex reasoning on 24 GiB+ memory.",
        },
    ];

    let presets: Vec<TrainPresetInfo> = SPECS
        .iter()
        .map(|s| {
            let cached_path = find_cached_hf_snapshot(s.repo_id).map(|p| p.display().to_string());
            TrainPresetInfo {
                id: s.id,
                repo_id: s.repo_id,
                label: s.label,
                params: s.params,
                approx_vram_q4_gib: s.vram_q4_gib,
                approx_download_gib: s.download_gib,
                recommended: s.recommended,
                cached: cached_path.is_some(),
                cached_path,
                summary: s.summary,
            }
        })
        .collect();

    let hf_token_configured = std::env::var("HF_TOKEN")
        .ok()
        .is_some_and(|t| !t.trim().is_empty());

    Json(serde_json::json!({
        "presets": presets,
        "hfTokenConfigured": hf_token_configured,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PreviewDatasetRequest {
    inline_data: Option<String>,
    inline_format: Option<String>,
    data_path: Option<String>,
    eval_data_path: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PreviewSampleRow {
    prompt: String,
    completion: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PreviewDatasetResponse {
    detected_kind: String,
    row_count: usize,
    duplicate_count: usize,
    empty_count: usize,
    leakage_count: usize,
    leakage_samples: Vec<String>,
    samples: Vec<PreviewSampleRow>,
    warnings: Vec<String>,
    ready: bool,
}

fn normalize_leakage_key(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn compute_prompt_leakage_against_path(
    train_prompt_keys: &HashSet<String>,
    eval_path: &FsPath,
) -> (usize, Vec<String>) {
    let Ok(ev_prev) = preview_dataset_samples(eval_path, 20) else {
        return (0, Vec::new());
    };
    let mut leaked = 0_usize;
    let mut snippets = Vec::new();
    for (p, _) in ev_prev.samples {
        let key = normalize_leakage_key(&p);
        if !key.is_empty() && train_prompt_keys.contains(&key) {
            leaked += 1;
            if snippets.len() < 5 {
                snippets.push(truncate_str_chars(&p, 90));
            }
        }
    }
    (leaked, snippets)
}

fn truncate_str_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_owned()
    } else {
        let head: String = trimmed.chars().take(max_chars).collect();
        format!("{head}...")
    }
}

fn extract_preview_pair_from_json(val: &serde_json::Value) -> Option<(String, String)> {
    let obj = val.as_object()?;
    if let Some(arr) = obj.get("messages").and_then(|v| v.as_array()) {
        let user = arr
            .iter()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .unwrap_or("");
        let asst = arr
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .unwrap_or("");
        return Some((user.to_owned(), asst.to_owned()));
    }
    if let Some(arr) = obj.get("conversations").and_then(|v| v.as_array()) {
        let user = arr
            .iter()
            .find(|m| {
                matches!(
                    m.get("from").and_then(|r| r.as_str()),
                    Some("human" | "user")
                )
            })
            .and_then(|m| m.get("value"))
            .and_then(|c| c.as_str())
            .unwrap_or("");
        let asst = arr
            .iter()
            .rev()
            .find(|m| {
                matches!(
                    m.get("from").and_then(|r| r.as_str()),
                    Some("gpt" | "assistant" | "model")
                )
            })
            .and_then(|m| m.get("value"))
            .and_then(|c| c.as_str())
            .unwrap_or("");
        return Some((user.to_owned(), asst.to_owned()));
    }
    if let (Some(inst), Some(out)) = (
        obj.get("instruction").and_then(|v| v.as_str()),
        obj.get("output").and_then(|v| v.as_str()),
    ) {
        let inp = obj.get("input").and_then(|v| v.as_str()).unwrap_or("");
        let prompt = if inp.trim().is_empty() {
            inst.to_owned()
        } else {
            format!("{inst}\n{inp}")
        };
        return Some((prompt, out.to_owned()));
    }
    if let (Some(p), Some(c)) = (
        obj.get("prompt")
            .or_else(|| obj.get("question"))
            .or_else(|| obj.get("user"))
            .and_then(|v| v.as_str()),
        obj.get("completion")
            .or_else(|| obj.get("answer"))
            .or_else(|| obj.get("chosen"))
            .or_else(|| obj.get("response"))
            .or_else(|| obj.get("output"))
            .or_else(|| obj.get("assistant"))
            .and_then(|v| v.as_str()),
    ) {
        return Some((p.to_owned(), c.to_owned()));
    }
    if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
        return Some(("(plain text)".to_owned(), t.to_owned()));
    }
    None
}

fn parse_simple_delimited(text: &str, delim: char) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut cell = String::new();
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cell.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cell.push(ch);
            }
        } else if ch == '"' && cell.is_empty() {
            in_quotes = true;
        } else if ch == delim {
            row.push(std::mem::take(&mut cell));
        } else if ch == '\n' {
            if cell.ends_with('\r') {
                cell.pop();
            }
            row.push(std::mem::take(&mut cell));
            if row.iter().any(|c| !c.trim().is_empty()) {
                rows.push(std::mem::take(&mut row));
            } else {
                row.clear();
            }
        } else {
            cell.push(ch);
        }
    }
    if cell.ends_with('\r') {
        cell.pop();
    }
    if !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        if row.iter().any(|c| !c.trim().is_empty()) {
            rows.push(row);
        }
    }
    rows
}

/// `POST /v1/train/preview` — zero-GPU instant dataset health check & sample preview for Studio
/// Step 1.
#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
async fn preview_train_dataset(
    State(state): State<TensaServerState>,
    Json(req): Json<PreviewDatasetRequest>,
) -> Response {
    if req.inline_data.is_none() && req.data_path.is_none() {
        return TrainApiError::bad_request("provide either `inlineData` or `dataPath`")
            .into_response();
    }

    let resolved_eval_path = if let Some(ref ep) = req.eval_data_path
        && !ep.trim().is_empty()
    {
        let trimmed = ep.trim();
        if let Some(spec_res) = HfDatasetSpec::parse(trimmed)
            .map_err(|e| TrainApiError::bad_request(e.to_string()))
            .transpose()
        {
            match spec_res {
                Ok(spec) => {
                    let opts = HfDatasetPullOptions::from_env();
                    match resolve_or_download_hf_dataset(&spec, &opts).await {
                        Ok((dir, _)) => Some(dir),
                        Err(e) => {
                            return TrainApiError::bad_request(format!(
                                "failed to fetch eval dataset `{trimmed}`: {e}"
                            ))
                            .into_response();
                        }
                    }
                }
                Err(e) => return e.into_response(),
            }
        } else {
            match resolve_output_dir(
                trimmed,
                "evalDataPath",
                crate::train_manager(&state)
                    .config
                    .allowed_output_root
                    .as_deref(),
                true,
            ) {
                Ok(p) => Some(p),
                Err(e) => return e.into_response(),
            }
        }
    } else {
        None
    };

    if let Some(ref dp) = req.data_path {
        let trimmed = dp.trim();
        let resolved = if let Some(spec_res) = HfDatasetSpec::parse(trimmed)
            .map_err(|e| TrainApiError::bad_request(e.to_string()))
            .transpose()
        {
            match spec_res {
                Ok(spec) => {
                    let opts = HfDatasetPullOptions::from_env();
                    match resolve_or_download_hf_dataset(&spec, &opts).await {
                        Ok((dir, _)) => dir,
                        Err(e) => {
                            return TrainApiError::bad_request(format!(
                                "failed to fetch `{trimmed}`: {e}"
                            ))
                            .into_response();
                        }
                    }
                }
                Err(e) => return e.into_response(),
            }
        } else {
            match resolve_output_dir(
                trimmed,
                "dataPath",
                crate::train_manager(&state)
                    .config
                    .allowed_output_root
                    .as_deref(),
                true,
            ) {
                Ok(p) => p,
                Err(e) => return e.into_response(),
            }
        };

        let eval_path_clone = resolved_eval_path.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<PreviewDatasetResponse, String> {
            let kind = detect_dataset_kind(&resolved).map_err(|e| e.to_string())?;
            let (row_count, duplicate_count, raw_samples) =
                match preview_dataset_samples(&resolved, 20) {
                    Ok(v) => (v.total_rows, v.duplicate_count, v.samples),
                    Err(_) => (count_jsonl_examples(&resolved).unwrap_or(0), 0, Vec::new()),
                };
            let train_keys: HashSet<String> = raw_samples
                .iter()
                .map(|(p, _)| normalize_leakage_key(p))
                .filter(|k| !k.is_empty())
                .collect();
            let (leakage_count, leakage_samples) =
                eval_path_clone.as_deref().map_or((0, Vec::new()), |ep| {
                    compute_prompt_leakage_against_path(&train_keys, ep)
                });
            let samples: Vec<PreviewSampleRow> = raw_samples
                .into_iter()
                .take(3)
                .map(|(p, c)| PreviewSampleRow {
                    prompt: p.chars().take(180).collect(),
                    completion: c.chars().take(180).collect(),
                })
                .collect();
            let mut warnings = Vec::new();
            if row_count == 0 {
                warnings.push("Dataset appears to contain 0 readable examples.".to_owned());
            } else if row_count < 10 {
                warnings.push(format!(
                    "Only {row_count} examples found — 20+ examples give much stronger \
                     generalization."
                ));
            }
            if duplicate_count > 0 {
                warnings.push(format!(
                    "Detected {duplicate_count} duplicate row(s) in preview window — consider \
                     clicking Clean & Deduplicate or running `tensa data inspect --fix-out`."
                ));
            }
            if leakage_count > 0 {
                warnings.push(format!(
                    "DATA LEAKAGE: {leakage_count} eval prompt(s) overlap with training data!"
                ));
            }
            let kind_str = format!("{kind:?}").to_ascii_lowercase();
            Ok(PreviewDatasetResponse {
                detected_kind: kind_str,
                row_count,
                duplicate_count,
                empty_count: 0,
                leakage_count,
                leakage_samples,
                samples,
                warnings,
                ready: row_count > 0,
            })
        })
        .await;

        return match res {
            Ok(Ok(preview)) => Json(preview).into_response(),
            Ok(Err(e)) => TrainApiError::bad_request(e).into_response(),
            Err(e) => TrainApiError::internal(format!("preview task failed: {e}")).into_response(),
        };
    }

    let raw = req.inline_data.unwrap_or_default();
    if raw.len() > MAX_INLINE_DATA_BYTES {
        return TrainApiError::bad_request(format!(
            "`inlineData` exceeds {MAX_INLINE_DATA_BYTES} bytes"
        ))
        .into_response();
    }
    let fmt = req
        .inline_format
        .unwrap_or_else(|| "jsonl".to_owned())
        .trim()
        .to_ascii_lowercase();

    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut empty_count = 0_usize;
    let mut detected_kind = "sft".to_owned();

    if matches!(fmt.as_str(), "csv" | "tsv") {
        let delim = if fmt == "tsv" { '\t' } else { ',' };
        let rows = parse_simple_delimited(&raw, delim);
        if let Some((header, data_rows)) = rows.split_first() {
            let cols: Vec<String> = header
                .iter()
                .map(|c| c.trim().to_ascii_lowercase())
                .collect();
            if cols.iter().any(|c| c == "chosen") && cols.iter().any(|c| c == "rejected") {
                detected_kind = "dpo".to_owned();
            }
            let p_idx = cols
                .iter()
                .position(|c| {
                    matches!(
                        c.as_str(),
                        "prompt" | "question" | "instruction" | "user" | "input"
                    )
                })
                .unwrap_or(0);
            let c_idx = cols
                .iter()
                .position(|c| {
                    matches!(
                        c.as_str(),
                        "completion" | "answer" | "output" | "assistant" | "response" | "chosen"
                    )
                })
                .unwrap_or(1);
            for r in data_rows {
                let p = r.get(p_idx).cloned().unwrap_or_default();
                let c = r.get(c_idx).cloned().unwrap_or_default();
                if p.trim().is_empty() || c.trim().is_empty() {
                    empty_count += 1;
                } else {
                    pairs.push((p, c));
                }
            }
        }
    } else if matches!(fmt.as_str(), "md" | "txt") {
        detected_kind = "text_corpus".to_owned();
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            pairs.push(("(document)".to_owned(), trimmed.to_owned()));
        }
    } else {
        for line in raw.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(t) {
                if let Some(obj) = val.as_object() {
                    if obj.contains_key("chosen") && obj.contains_key("rejected") {
                        detected_kind = "dpo".to_owned();
                    } else if obj.contains_key("prompt")
                        && obj.contains_key("answer")
                        && !obj.contains_key("completion")
                    {
                        detected_kind = "grpo".to_owned();
                    }
                }
                if let Some((p, c)) = extract_preview_pair_from_json(&val) {
                    if c.trim().is_empty() {
                        empty_count += 1;
                    } else {
                        pairs.push((p, c));
                    }
                } else {
                    empty_count += 1;
                }
            } else {
                empty_count += 1;
            }
        }
    }

    let mut seen = HashSet::new();
    let mut duplicate_count = 0_usize;
    for (p, _) in &pairs {
        let key = normalize_leakage_key(p);
        if !key.is_empty() && !seen.insert(key) {
            duplicate_count += 1;
        }
    }
    let (leakage_count, leakage_samples) =
        resolved_eval_path.as_deref().map_or((0, Vec::new()), |ep| {
            compute_prompt_leakage_against_path(&seen, ep)
        });

    let mut warnings = Vec::new();
    if pairs.is_empty() {
        warnings.push(
            "No valid training rows detected — check column headers or JSON syntax.".to_owned(),
        );
    } else if pairs.len() < 10 {
        warnings.push(format!(
            "Only {} examples found — add 20+ examples for reliable held-out validation.",
            pairs.len()
        ));
    }
    if empty_count > 0 {
        warnings.push(format!(
            "{empty_count} row(s) had missing answers or malformed syntax and will be skipped."
        ));
    }
    if duplicate_count > 0 {
        warnings.push(format!(
            "{duplicate_count} duplicate prompt(s) detected — removing duplicates reduces \
             overfitting."
        ));
    }
    if leakage_count > 0 {
        warnings.push(format!(
            "DATA LEAKAGE: {leakage_count} eval prompt(s) overlap with training data — remove \
             leaked rows before trusting validation metrics."
        ));
    }

    let samples: Vec<PreviewSampleRow> = pairs
        .iter()
        .take(5)
        .map(|(p, c)| PreviewSampleRow {
            prompt: truncate_str_chars(p, 240),
            completion: truncate_str_chars(c, 240),
        })
        .collect();

    Json(PreviewDatasetResponse {
        detected_kind,
        row_count: pairs.len(),
        duplicate_count,
        empty_count,
        leakage_count,
        leakage_samples,
        samples,
        warnings,
        ready: !pairs.is_empty(),
    })
    .into_response()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CleanDatasetRequest {
    inline_data: Option<String>,
    inline_format: Option<String>,
    data_path: Option<String>,
}

/// `POST /v1/train/clean` — cleans and canonically deduplicates an inline dataset (or local
/// `.parquet`/`.csv`/`.tsv`/`.jsonl` file) into ready-to-train JSONL for Studio Step 1.
#[allow(clippy::disallowed_methods)]
async fn clean_train_dataset(
    State(state): State<TensaServerState>,
    Json(req): Json<CleanDatasetRequest>,
) -> Response {
    if req.inline_data.is_none() && req.data_path.is_none() {
        return TrainApiError::bad_request("provide either `inlineData` or `dataPath`")
            .into_response();
    }
    if let Some(ref raw) = req.inline_data
        && (raw.trim().is_empty() || raw.len() > MAX_INLINE_DATA_BYTES)
    {
        return TrainApiError::bad_request(format!(
            "`inlineData` must be non-empty and <= {MAX_INLINE_DATA_BYTES} bytes"
        ))
        .into_response();
    }

    let resolved_path = if let Some(ref dp) = req.data_path {
        match resolve_output_dir(
            dp.trim(),
            "dataPath",
            crate::train_manager(&state)
                .config
                .allowed_output_root
                .as_deref(),
            true,
        ) {
            Ok(p) => Some(p),
            Err(e) => return e.into_response(),
        }
    } else {
        None
    };

    let fmt = req
        .inline_format
        .as_deref()
        .unwrap_or("jsonl")
        .trim()
        .to_ascii_lowercase();
    let ext = match fmt.as_str() {
        "csv" => "csv",
        "tsv" => "tsv",
        _ => "jsonl",
    };
    let inline_data = req.inline_data;

    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let tmp_dir = std::env::temp_dir().join(format!("tensa_clean_{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
        let run = (|| -> Result<serde_json::Value, String> {
            let src_path = if let Some(p) = resolved_path {
                p
            } else {
                let p = tmp_dir.join(format!("input.{ext}"));
                std::fs::write(&p, inline_data.as_deref().unwrap_or(""))
                    .map_err(|e| e.to_string())?;
                p
            };
            let out_path = tmp_dir.join("cleaned.jsonl");
            let summary = clean_sft_dataset_to_jsonl(&src_path, &out_path, None)
                .map_err(|e| e.to_string())?;
            let cleaned_jsonl = std::fs::read_to_string(&out_path).map_err(|e| e.to_string())?;
            Ok(serde_json::json!({
                "inputRows": summary.input_rows,
                "keptRows": summary.kept_rows,
                "removedDuplicates": summary.removed_duplicates,
                "removedMalformed": summary.removed_malformed,
                "removedTruncated": summary.removed_truncated,
                "cleanedJsonl": cleaned_jsonl,
            }))
        })();
        let _ = std::fs::remove_dir_all(&tmp_dir);
        run
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => TrainApiError::bad_request(format!("clean failed: {e}")).into_response(),
        Err(e) => TrainApiError::internal(format!("clean worker panicked: {e}")).into_response(),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CompareJobRequest {
    prompt: String,
    max_new_tokens: Option<usize>,
    system_prompt: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct CompareJobResponse {
    prompt: String,
    base_output: String,
    tuned_output: String,
    base_ms: u64,
    tuned_ms: u64,
}

/// `POST /v1/train/jobs/{id}/compare` — live side-by-side Base vs Fine-Tuned inference for any
/// new user prompt right inside Studio Step 4.
async fn compare_train_job(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<CompareJobRequest>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let prompt_text = req.prompt.trim().to_owned();
    if prompt_text.is_empty() || prompt_text.len() > 8192 {
        return TrainApiError::bad_request("`prompt` must be 1..=8192 bytes").into_response();
    }
    let max_new_tokens = req.max_new_tokens.unwrap_or(96).clamp(1, 512);

    let job_info = match crate::train_manager(&state).jobs.get(&id) {
        Some(entry) => match entry.value().state.read() {
            Ok(g) => g.clone(),
            Err(_) => {
                return TrainApiError::internal("job state lock poisoned".to_owned())
                    .into_response();
            }
        },
        None => {
            return TrainApiError::not_found(format!("training job `{id}` not found"))
                .into_response();
        }
    };
    if job_info.status != "completed" {
        return TrainApiError::bad_request(format!(
            "job `{id}` is `{}` — wait until it completes before side-by-side testing",
            job_info.status
        ))
        .into_response();
    }

    let model_dir = PathBuf::from(&job_info.model);
    let adapter_dir = PathBuf::from(&job_info.out_dir);
    let quant =
        parse_quant_mode(&job_info.quant, 64).unwrap_or(BaseQuantMode::Q4 { group_size: 64 });
    let effective_system = req
        .system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| read_peft_adapter_metadata(&adapter_dir).1);

    // Fast path: reuse the warm hot-mounted GPU inference engine when this exact model & adapter
    // are already resident in VRAM (sub-second comparison instead of a cold disk reload).
    let warm_slot = crate::train_manager(&state)
        .mounted
        .read()
        .ok()
        .and_then(|g| g.clone())
        .filter(|m| {
            m.model_dir == job_info.model
                && m.adapter_dir == job_info.out_dir
                && m.quant == job_info.quant
        });
    if let Some(slot) = warm_slot {
        let mut msgs = Vec::with_capacity(2);
        if let Some(sys) = effective_system {
            msgs.push(ChatMessage {
                role: "system".to_owned(),
                content: sys,
            });
        }
        msgs.push(ChatMessage {
            role: "user".to_owned(),
            content: prompt_text.clone(),
        });
        let t_base = Instant::now();
        let base_output = match slot
            .service
            .generate_chat_text(msgs.clone(), None, max_new_tokens, 0.0, 42)
            .await
        {
            Ok(s) => s,
            Err(e) => {
                return TrainApiError::internal(format!("base generation failed: {e}"))
                    .into_response();
            }
        };
        let base_ms = u64::try_from(t_base.elapsed().as_millis()).unwrap_or(u64::MAX);

        let t_tuned = Instant::now();
        let tuned_output = match slot
            .service
            .generate_chat_text(msgs, Some(slot.name.clone()), max_new_tokens, 0.0, 42)
            .await
        {
            Ok(s) => s,
            Err(e) => {
                return TrainApiError::internal(format!("tuned generation failed: {e}"))
                    .into_response();
            }
        };
        let tuned_ms = u64::try_from(t_tuned.elapsed().as_millis()).unwrap_or(u64::MAX);

        return Json(CompareJobResponse {
            prompt: prompt_text,
            base_output: base_output.trim().to_owned(),
            tuned_output: tuned_output.trim().to_owned(),
            base_ms,
            tuned_ms,
        })
        .into_response();
    }

    let Ok(permit) = Arc::clone(&crate::train_manager(&state).session_slots).try_acquire_owned()
    else {
        return TrainApiError::capacity("GPU training slot is currently busy; try again shortly")
            .into_response();
    };

    let res = tokio::task::spawn_blocking(move || -> Result<CompareJobResponse, String> {
        let _permit = permit;
        let backend =
            Arc::new(tensa::DefaultBackend::open().map_err(|e| format!("GPU init failed: {e}"))?);
        let model = Arc::new(
            CausalLmModel::load_with_quant(backend, &model_dir, quant)
                .map_err(|e| format!("model load failed: {e}"))?
                .with_system_prompt(effective_system.as_deref()),
        );
        let mut engine = CausalLmInferenceEngine::new(Arc::clone(&model), 2048)
            .map_err(|e| format!("inference engine init failed: {e}"))?;
        engine
            .register_adapter("tuned", &adapter_dir)
            .map_err(|e| format!("failed attaching trained adapter: {e}"))?;

        let prompt_ids = if model.chat_template().is_fallback()
            && model.chat_template().system_prompt().is_none()
        {
            model
                .tokenizer()
                .encode(prompt_text.as_str(), true)
                .map_err(|e| format!("prompt encoding failed: {e}"))?
                .get_ids()
                .to_vec()
        } else {
            let msgs = vec![ChatMessage {
                role: "user".to_owned(),
                content: prompt_text.clone(),
            }];
            engine
                .encode_chat_prompt(&msgs)
                .map_err(|e| format!("prompt encoding failed: {e}"))?
        };
        let params = SamplingParams {
            max_new_tokens,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: model.config().eos_token_ids.clone(),
        };

        let t_base = Instant::now();
        let mut base_output = String::new();
        let _ = engine
            .generate_stream(&prompt_ids, &params, None, None, 42, |_, delta| {
                base_output.push_str(delta);
                true
            })
            .map_err(|e| format!("base generation failed: {e}"))?;
        let base_ms = u64::try_from(t_base.elapsed().as_millis()).unwrap_or(u64::MAX);

        let t_tuned = Instant::now();
        let mut tuned_output = String::new();
        let _ = engine
            .generate_stream(&prompt_ids, &params, Some("tuned"), None, 42, |_, delta| {
                tuned_output.push_str(delta);
                true
            })
            .map_err(|e| format!("tuned generation failed: {e}"))?;
        let tuned_ms = u64::try_from(t_tuned.elapsed().as_millis()).unwrap_or(u64::MAX);

        Ok(CompareJobResponse {
            prompt: prompt_text,
            base_output: base_output.trim().to_owned(),
            tuned_output: tuned_output.trim().to_owned(),
            base_ms,
            tuned_ms,
        })
    })
    .await;

    match res {
        Ok(Ok(cmp)) => Json(cmp).into_response(),
        Ok(Err(e)) => TrainApiError::internal(e).into_response(),
        Err(e) => TrainApiError::internal(format!("compare worker panicked: {e}")).into_response(),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MountJobAdapterRequest {
    name: Option<String>,
}

/// `POST /v1/train/jobs/{id}/mount` — hot-mounts a completed training job's PEFT LoRA adapter for
/// instant multi-turn live chat without needing `--lm-model` at server startup or any restart.
#[allow(clippy::too_many_lines)]
async fn mount_train_job_adapter(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<MountJobAdapterRequest>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let name = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("quick-ft")
        .to_owned();
    if let Err(e) = validate_identifier(&name, "adapter name") {
        return e.into_response();
    }

    let job_info = match crate::train_manager(&state).jobs.get(&id) {
        Some(entry) => match entry.value().state.read() {
            Ok(g) => g.clone(),
            Err(_) => {
                return TrainApiError::internal("job state lock poisoned".to_owned())
                    .into_response();
            }
        },
        None => {
            return TrainApiError::not_found(format!("training job `{id}` not found"))
                .into_response();
        }
    };
    if job_info.status != "completed" {
        return TrainApiError::bad_request(format!(
            "job `{id}` is `{}` — wait until training completes before mounting",
            job_info.status
        ))
        .into_response();
    }

    let model_dir = PathBuf::from(&job_info.model);
    let adapter_dir = PathBuf::from(&job_info.out_dir);
    let quant_mode =
        parse_quant_mode(&job_info.quant, 64).unwrap_or(BaseQuantMode::Q4 { group_size: 64 });

    if let Some(svc) = crate::causal_lm_service(&state) {
        let _ = svc
            .register_adapter_dir(name.clone(), adapter_dir.clone())
            .await;
    }

    let existing = crate::train_manager(&state)
        .mounted
        .read()
        .ok()
        .and_then(|g| g.clone())
        .filter(|m| m.model_dir == job_info.model && m.quant == job_info.quant);

    let slot_res = if let Some(mut slot) = existing {
        slot.service
            .register_adapter_dir(name.clone(), adapter_dir.clone())
            .await
            .map(|_| {
                slot.name = name.clone();
                slot.adapter_dir = job_info.out_dir.clone();
                slot
            })
    } else {
        if let Ok(mut g) = crate::train_manager(&state).mounted.write() {
            *g = None;
        }
        let reclaimed_inference = state.models.unload_all_idle().await;
        if reclaimed_inference > 0 {
            tracing::info!(
                reclaimed_inference,
                "unloaded idle inference models before hot-mounting trained LoRA adapter"
            );
        }
        let cfg = crate::causal_lm::CausalLmServiceConfig {
            model_id: name.clone(),
            model_dir,
            quant: quant_mode,
            adapters: vec![(name.clone(), adapter_dir)],
            cartridges: Vec::new(),
            routers: Vec::new(),
            allowed_artifact_root: crate::train_manager(&state)
                .config
                .allowed_output_root
                .clone(),
        };
        let model_str = job_info.model.clone();
        let out_str = job_info.out_dir.clone();
        let quant_str = job_info.quant.clone();
        let adapter_name = name.clone();
        tokio::task::spawn_blocking(move || -> Result<MountedAdapterSlot, String> {
            let backend = Arc::new(
                tensa::DefaultBackend::open().map_err(|e| format!("GPU init failed: {e}"))?,
            );
            let service = crate::causal_lm::CausalLmService::spawn(backend, cfg)?;
            Ok(MountedAdapterSlot {
                name: adapter_name,
                model_dir: model_str,
                adapter_dir: out_str,
                quant: quant_str,
                service,
            })
        })
        .await
        .map_err(|e| format!("mount worker panicked: {e}"))
        .and_then(|r| r)
    };

    match slot_res {
        Ok(slot) => {
            let resp = serde_json::json!({
                "mounted": true,
                "name": slot.name,
                "modelId": format!("lora:{}", slot.name),
                "baseModelId": format!("lora:{}:base", slot.name),
                "model": slot.model_dir,
                "adapterDir": slot.adapter_dir,
                "quant": slot.quant,
                "endpoint": "/v1/chat/completions",
            });
            if let Ok(mut g) = crate::train_manager(&state).mounted.write() {
                *g = Some(slot);
            }
            Json(resp).into_response()
        }
        Err(e) => TrainApiError::bad_request(format!("mount failed: {e}")).into_response(),
    }
}

/// `GET /v1/train/mounted` — returns metadata about the currently hot-mounted LoRA adapter.
async fn get_mounted_adapter(State(state): State<TensaServerState>) -> Response {
    let info = crate::train_manager(&state)
        .mounted
        .read()
        .ok()
        .and_then(|g| {
            g.as_ref().map(|m| {
                serde_json::json!({
                    "name": m.name,
                    "modelId": format!("lora:{}", m.name),
                    "baseModelId": format!("lora:{}:base", m.name),
                    "model": m.model_dir,
                    "adapterDir": m.adapter_dir,
                    "quant": m.quant,
                })
            })
        });
    Json(serde_json::json!({ "mounted": info })).into_response()
}

/// `DELETE /v1/train/mounted` — unmounts the live adapter and releases GPU memory immediately.
async fn unmount_live_adapter(State(state): State<TensaServerState>) -> Response {
    if let Ok(mut g) = crate::train_manager(&state).mounted.write() {
        *g = None;
    }
    let reclaimed_inference = state.models.unload_all_idle().await;
    if reclaimed_inference > 0 {
        tracing::info!(
            reclaimed_inference,
            "unloaded idle inference models before launching local training job"
        );
    }
    Json(serde_json::json!({ "unmounted": true })).into_response()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MountedChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MountedChatRequest {
    messages: Vec<MountedChatMessage>,
    #[serde(default = "default_true_flag")]
    use_adapter: bool,
    max_new_tokens: Option<usize>,
    temperature: Option<f32>,
    system_prompt: Option<String>,
}

const fn default_true_flag() -> bool {
    true
}

/// `POST /v1/train/mounted/chat` — runs an instant multi-turn chat turn against the hot-mounted
/// LoRA adapter (or its frozen Base model when `useAdapter: false`).
async fn chat_with_mounted_adapter(
    State(state): State<TensaServerState>,
    Json(req): Json<MountedChatRequest>,
) -> Response {
    if req.messages.is_empty() || req.messages.len() > 64 {
        return TrainApiError::bad_request("`messages` must contain 1..=64 turns").into_response();
    }
    let Some(slot) = crate::train_manager(&state)
        .mounted
        .read()
        .ok()
        .and_then(|g| g.clone())
    else {
        return TrainApiError::not_found(
            "no fine-tuned adapter is currently mounted — click Mount Live first".to_owned(),
        )
        .into_response();
    };
    let mut msgs: Vec<ChatMessage> = req
        .messages
        .into_iter()
        .map(|m| ChatMessage {
            role: m.role,
            content: m.content,
        })
        .collect();
    if !msgs.first().is_some_and(|m| m.role == "system") {
        let sys = req
            .system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| read_peft_adapter_metadata(FsPath::new(&slot.adapter_dir)).1);
        if let Some(s) = sys {
            msgs.insert(
                0,
                ChatMessage {
                    role: "system".to_owned(),
                    content: s,
                },
            );
        }
    }
    let adapter = req.use_adapter.then(|| slot.name.clone());
    let max_new = req.max_new_tokens.unwrap_or(160).clamp(1, 1024);
    let temp = req.temperature.unwrap_or(0.2).clamp(0.0, 2.0);
    let t0 = Instant::now();
    match slot
        .service
        .generate_chat_text(msgs, adapter, max_new, temp, 42)
        .await
    {
        Ok(reply) => {
            let latency_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
            Json(serde_json::json!({
                "reply": reply.trim(),
                "latencyMs": latency_ms,
                "usingAdapter": req.use_adapter,
                "adapterName": slot.name,
            }))
            .into_response()
        }
        Err(e) => {
            TrainApiError::bad_request(format!("chat generation failed: {e}")).into_response()
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PushTrainArtifactRequest {
    path: String,
    repo_id: String,
    #[serde(default)]
    is_dataset: bool,
    #[serde(default)]
    private: bool,
    commit_message: Option<String>,
    /// Optional Hugging Face write token when `HF_TOKEN` is not set on the server process.
    token: Option<String>,
}

/// `POST /v1/train/push` — one-click push of a trained PEFT adapter, merged model, or dataset to
/// Hugging Face Hub directly from Tensa Studio.
async fn push_train_artifact(
    State(state): State<TensaServerState>,
    Json(req): Json<PushTrainArtifactRequest>,
) -> Response {
    let source_path = match resolve_output_dir(
        &req.path,
        "path",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        true,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let raw_token = req.token.filter(|t| !t.trim().is_empty()).or_else(|| {
        std::env::var("HF_TOKEN")
            .ok()
            .filter(|t| !t.trim().is_empty())
    });
    let Some(tok) = raw_token else {
        return TrainApiError::bad_request(
            "missing HuggingFace write token: set HF_TOKEN on the server or paste your hf_... \
             write token",
        )
        .into_response();
    };
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());

    let opts = PushHubOptions {
        source_path,
        repo_id: req.repo_id.trim().to_owned(),
        is_dataset: req.is_dataset,
        private: req.private,
        commit_message: req
            .commit_message
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "Upload trained model via Tensa Studio".to_owned()),
        endpoint,
        token: SecretString::from(tok.trim().to_owned()),
    };

    match push_to_hf_hub(&opts).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => {
            TrainApiError::bad_request(format!("HuggingFace push failed: {e}")).into_response()
        }
    }
}

/// `GET /v1/train/runs/{id}/details` — replays persisted `metrics.jsonl` curves and
/// `eval_report.json` Before/After samples for any historical run recorded in `train_runs.db`.
#[allow(clippy::disallowed_methods)]
async fn get_train_run_details(Path(id): Path<String>) -> Response {
    if let Err(e) = validate_identifier(&id, "run id") {
        return e.into_response();
    }
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let db_path = train_runs_db_path();
        if !db_path.is_file() {
            return Err(format!("run `{id}` not found"));
        }
        let conn = rusqlite::Connection::open_with_flags(
            &db_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|e| e.to_string())?;
        let out_dir: String = conn
            .query_row(
                "SELECT out_dir FROM train_runs WHERE run_id = ?1",
                rusqlite::params![id],
                |row| row.get(0),
            )
            .map_err(|_| format!("run `{id}` not found"))?;
        let dir = PathBuf::from(&out_dir);
        let mut metrics = Vec::new();
        if let Ok(raw) = std::fs::read_to_string(dir.join("metrics.jsonl")) {
            for line in raw.lines().take(2000) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(line.trim()) {
                    metrics.push(val);
                }
            }
        }
        let report: Option<serde_json::Value> =
            std::fs::read_to_string(dir.join("eval_report.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
        Ok(serde_json::json!({
            "runId": id,
            "outDir": out_dir,
            "metrics": metrics,
            "report": report,
        }))
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => TrainApiError::not_found(e).into_response(),
        Err(e) => TrainApiError::internal(format!("details task failed: {e}")).into_response(),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SynthDatasetRequest {
    idea: String,
    count: Option<usize>,
    api_base: Option<String>,
    api_model: Option<String>,
    api_key: Option<String>,
    seed_examples: Option<String>,
}

fn parse_synth_jsonl_pairs(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let t = line.trim().trim_start_matches('-').trim();
        if t.starts_with('{')
            && t.ends_with('}')
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(t)
            && let (Some(p), Some(c)) = (
                v.get("prompt")
                    .or_else(|| v.get("question"))
                    .and_then(serde_json::Value::as_str),
                v.get("completion")
                    .or_else(|| v.get("answer"))
                    .or_else(|| v.get("output"))
                    .and_then(serde_json::Value::as_str),
            )
        {
            out.push((p.to_owned(), c.to_owned()));
        }
    }
    if !out.is_empty() {
        return out;
    }
    if let (Some(l), Some(r)) = (raw.find('['), raw.rfind(']'))
        && l < r
        && let Ok(serde_json::Value::Array(arr)) = serde_json::from_str(&raw[l..=r])
    {
        for v in arr {
            if let (Some(p), Some(c)) = (
                v.get("prompt")
                    .or_else(|| v.get("question"))
                    .and_then(serde_json::Value::as_str),
                v.get("completion")
                    .or_else(|| v.get("answer"))
                    .or_else(|| v.get("output"))
                    .and_then(serde_json::Value::as_str),
            ) {
                out.push((p.to_owned(), c.to_owned()));
            }
        }
    }
    out
}

/// `POST /v1/train/synth` — generates clean, deduplicated SFT JSONL pairs from a plain-language
/// idea via an OpenAI-compatible endpoint (uses explicit `apiBase`/`apiKey`, `OPENAI_API_KEY`, or
/// automatically routes to an available local chat model served by this `tensa serve` instance).
async fn synth_train_dataset(
    State(state): State<TensaServerState>,
    headers: axum::http::HeaderMap,
    Json(req): Json<SynthDatasetRequest>,
) -> Response {
    let idea = req.idea.trim();
    if idea.is_empty() || idea.len() > 4096 {
        return TrainApiError::bad_request("`idea` must be 1..=4096 bytes").into_response();
    }
    let count = req.count.unwrap_or(20).clamp(1, 200);
    let api_key = req
        .api_key
        .filter(|k| !k.trim().is_empty())
        .or_else(|| {
            std::env::var("OPENAI_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty())
        })
        .unwrap_or_default();

    let local_origin = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .filter(|h| !h.trim().is_empty())
        .map_or_else(
            || "http://127.0.0.1:8420".to_owned(),
            |h| format!("http://{}", h.trim()),
        );

    let (url, api_model) = if let Some(custom_base) = req.api_base.filter(|s| !s.trim().is_empty())
    {
        let u = format!("{}/chat/completions", custom_base.trim_end_matches('/'));
        let m = req
            .api_model
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "gpt-4o-mini".to_owned());
        (u, m)
    } else if !api_key.is_empty() {
        let m = req
            .api_model
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "gpt-4o-mini".to_owned());
        ("https://api.openai.com/v1/chat/completions".to_owned(), m)
    } else if crate::causal_lm_service(&state).is_some() {
        (
            format!("{local_origin}/v1/lm/chat/completions"),
            req.api_model
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "default".to_owned()),
        )
    } else {
        let local_chat = state.models.list_models().into_iter().find(|m| {
            let cap = format!("{:?}", m.descriptor.capabilities).to_ascii_lowercase();
            cap.contains("chat")
                || cap.contains("llm")
                || m.descriptor.id.to_ascii_lowercase().contains("qwen")
        });
        if let Some(m_info) = local_chat {
            (
                format!("{local_origin}/v1/chat/completions"),
                req.api_model
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(m_info.descriptor.id),
            )
        } else {
            return TrainApiError::bad_request(
                "No local chat model is loaded and OPENAI_API_KEY is not set. Enter an API key \
                 (or OpenAI-compatible API Base URL) above, or launch `tensa serve --lm-model \
                 qwen3-1.7b` for offline dataset generation.",
            )
            .into_response();
        }
    };

    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(90))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            return TrainApiError::internal(format!("HTTP client error: {e}")).into_response();
        }
    };

    let seed_ctx = req
        .seed_examples
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            format!(
                "\nStyle seed examples:\n{}\n",
                s.chars().take(2000).collect::<String>()
            )
        })
        .unwrap_or_default();

    let mut collected: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let batch_n = 10_usize;
    let max_rounds = (count.div_ceil(batch_n) * 2).clamp(2, 12);

    for round in 0..max_rounds {
        if collected.len() >= count {
            break;
        }
        let needed = (count - collected.len()).min(batch_n);
        let user_prompt = format!(
            "Task goal: {idea}\n{seed_ctx}Generate {needed} diverse, realistic training examples \
             (batch #{round}). Output ONLY valid JSONL lines (one JSON object per line with \
             string fields `prompt` and `completion`), with no extra commentary."
        );
        let mut http_req = client.post(&url).json(&serde_json::json!({
            "model": api_model,
            "temperature": 0.85,
            "messages": [
                {"role": "system", "content": "Output ONLY JSONL lines of {\"prompt\":\"...\",\"completion\":\"...\"}."},
                {"role": "user", "content": user_prompt}
            ]
        }));
        if !api_key.is_empty() {
            http_req = http_req.bearer_auth(&api_key);
        }
        let resp = match http_req.send().await {
            Ok(r) => r,
            Err(e) => {
                return TrainApiError::bad_request(format!(
                    "failed contacting synthesis API `{url}` (start a local chat model or supply \
                     an OpenAI-compatible API Base + Key): {e}"
                ))
                .into_response();
            }
        };
        if !resp.status().is_success() {
            let st = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return TrainApiError::bad_request(format!(
                "synthesis API returned HTTP {st}: {}",
                truncate_str_chars(&txt, 240)
            ))
            .into_response();
        }
        let body: serde_json::Value = match resp.json().await {
            Ok(v) => v,
            Err(e) => {
                return TrainApiError::bad_request(format!("invalid synthesis JSON: {e}"))
                    .into_response();
            }
        };
        let content = body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        for (p, c) in parse_synth_jsonl_pairs(content) {
            let key = p.trim().to_ascii_lowercase();
            if !key.is_empty() && !c.trim().is_empty() && seen.insert(key) {
                collected.push((p, c));
                if collected.len() >= count {
                    break;
                }
            }
        }
    }

    if collected.is_empty() {
        return TrainApiError::bad_request(
            "synthesis model returned 0 valid JSONL examples; try clarifying your idea or using a \
             stronger API model",
        )
        .into_response();
    }

    let mut jsonl = String::new();
    for (p, c) in &collected {
        if let Ok(line) = serde_json::to_string(&serde_json::json!({
            "prompt": p,
            "completion": c,
        })) {
            jsonl.push_str(&line);
            jsonl.push('\n');
        }
    }

    Json(serde_json::json!({
        "count": collected.len(),
        "jsonl": jsonl,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MergeAdapterRequest {
    model: String,
    adapter_dir: String,
    out_dir: String,
}

/// `POST /v1/train/merge` — offline zero-GPU-VRAM merge of a trained PEFT LoRA adapter into a
/// standalone Hugging Face safetensors model directory.
async fn merge_train_adapter(
    State(state): State<TensaServerState>,
    Json(req): Json<MergeAdapterRequest>,
) -> Response {
    let model_dir = match resolve_model_path_async(
        &req.model,
        &crate::train_manager(&state).config.allowed_model_roots,
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let adapter_dir = match resolve_output_dir(
        &req.adapter_dir,
        "adapterDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        true,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let out_dir = match resolve_output_dir(
        &req.out_dir,
        "outDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        false,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let out_display = out_dir.display().to_string();

    let res = tokio::task::spawn_blocking(move || {
        merge_peft_to_safetensors(&model_dir, &adapter_dir, &out_dir)
    })
    .await;

    match res {
        Ok(Ok(report)) => Json(serde_json::json!({
            "outDir": out_display,
            "shardsWritten": report.shards_written,
            "fusedProjections": report.fused_projections,
            "totalTensors": report.total_tensors,
            "totalBytes": report.total_bytes,
            "rank": report.rank,
            "scale": report.scale,
        }))
        .into_response(),
        Ok(Err(e)) => TrainApiError::bad_request(format!("merge failed: {e}")).into_response(),
        Err(e) => TrainApiError::internal(format!("merge worker panicked: {e}")).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_validate_identifiers_and_weight_selectors() {
        assert!(validate_identifier("snap_v1-ok", "snapshot").is_ok());
        assert!(validate_identifier("", "snapshot").is_err());
        assert!(validate_identifier("../escape", "snapshot").is_err());
        assert!(validate_identifier("bad/name", "snapshot").is_err());
        assert!(validate_identifier(&"a".repeat(65), "snapshot").is_err());

        assert_eq!(
            parse_weight_selector("current").expect("current"),
            WeightSelector::Current
        );
        assert_eq!(
            parse_weight_selector("base").expect("base"),
            WeightSelector::Base
        );
        assert_eq!(
            parse_weight_selector("snapshot:step_10").expect("snap"),
            WeightSelector::Snapshot("step_10".to_owned())
        );
        assert!(parse_weight_selector("snapshot:../bad").is_err());
        assert!(parse_weight_selector("unknown").is_err());
    }

    #[test]
    fn test_should_reject_path_traversal_and_root_escape() {
        let root = tempfile::tempdir().expect("tempdir");
        assert!(validate_raw_path_str("", "outDir").is_err());
        assert!(validate_raw_path_str("a\0b", "outDir").is_err());
        assert!(validate_raw_path_str("../etc", "outDir").is_err());
        assert!(resolve_output_dir("sub/ok", "outDir", Some(root.path()), false).is_ok());
        assert!(
            resolve_output_dir("/tmp/outside_escape", "outDir", Some(root.path()), false).is_err()
        );
    }

    #[test]
    fn test_pause_control_resumes_and_cancels_without_deadlock() {
        let pause = Arc::new(PauseControl::default());
        let cancel = Arc::new(AtomicBool::new(false));

        // 1. Fast path when unpaused
        assert!(!pause.wait_if_paused(&cancel));

        // 2. Pause -> resume unblocks worker with cancelled=false
        pause.pause();
        let p1 = Arc::clone(&pause);
        let c1 = Arc::clone(&cancel);
        let h1 = thread::spawn(move || p1.wait_if_paused(&c1));
        thread::sleep(Duration::from_millis(20));
        pause.resume();
        assert!(!h1.join().expect("resume join"));

        // 3. Pause -> cancel_and_wake unblocks worker with cancelled=true
        pause.pause();
        let p2 = Arc::clone(&pause);
        let c2 = Arc::clone(&cancel);
        let h2 = thread::spawn(move || p2.wait_if_paused(&c2));
        thread::sleep(Duration::from_millis(20));
        cancel.store(true, Ordering::Release);
        pause.cancel_and_wake();
        assert!(h2.join().expect("cancel join"));
    }
}
