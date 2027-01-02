//! Shared configuration, request/response DTOs, error mapping, and boundary validation
//! helpers for `/v1/train/*` endpoints.
#![forbid(unsafe_code)]

use std::{
    path::{Component, Path as FsPath, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{http::StatusCode, response::Response};
use serde::{Deserialize, Serialize};
use tensa_lm_train::{BaseQuantMode, Fp8StepTelemetry, LoraTarget, SftJobReport};
use tensa_server::routes::api_error;

use super::datasets::find_cached_hf_snapshot;
use crate::hf_hub::{
    HfDatasetPullOptions, default_hf_models_cache_root, download_hf_model_snapshot,
};

// Security & resource bounds enforced at HTTP boundaries.
pub(super) const DEFAULT_MAX_SESSIONS: usize = 2;
pub(super) const MAX_SNAPSHOTS_PER_SESSION: usize = 16;
pub(super) const MAX_PATH_BYTES: usize = 512;
pub(super) const MAX_NAME_BYTES: usize = 64;
pub(super) const MAX_BATCH_EXAMPLES: usize = 64;
pub(super) const MAX_SEQ_LEN: usize = 8192;
pub(super) const MAX_PROMPTS_PER_SAMPLE: usize = 32;
pub(super) const MAX_SAMPLES_PER_PROMPT: usize = 32;
pub(super) const MAX_TOTAL_SAMPLES: usize = 128;
pub(super) const MAX_NEW_TOKENS_CAP: usize = 2048;
pub(super) const MAX_TEXT_BYTES: usize = 256 * 1024;
pub(super) const MAX_INLINE_DATA_BYTES: usize = 8 * 1024 * 1024;
pub(super) const MAX_STOP_TOKENS: usize = 32;
pub(super) const ACTOR_QUEUE_CAPACITY: usize = 64;
pub(super) const EVENT_CHANNEL_CAPACITY: usize = 256;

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
    /// Active training precision (`"bf16"`, `"fp8"`, `"q8"`, `"q4"`, `"dynamic_q4"`).
    pub precision: String,
    /// Live Delayed-Scaling FP8 telemetry snapshot when FP8 is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fp8_telemetry: Option<Fp8StepTelemetry>,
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
    /// Optional first-class training precision (`"bf16"`, `"fp8"`, `"q8"`, `"q4"`). Takes
    /// precedence over `quant` and `fp8` when provided (`"fp8"` activates Delayed-Scaling FP8
    /// over BF16 base weights).
    pub precision: Option<String>,
    /// Optional Delayed-Scaling FP8 circular amax history length (`>= 1`, default `16`).
    pub fp8_amax_history: Option<usize>,
    /// Optional Delayed-Scaling FP8 safety margin (`-8..=8`, default `0`).
    pub fp8_margin: Option<i32>,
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

pub(super) fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(super) fn now_unix_ms() -> u64 {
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
    pub(super) fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "invalid_argument",
            message: msg.into(),
        }
    }

    pub(super) fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            code: "not_found",
            message: msg.into(),
        }
    }

    pub(super) fn conflict(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            code,
            message: msg.into(),
        }
    }

    pub(super) fn capacity(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: "session_capacity_exceeded",
            message: msg.into(),
        }
    }

    pub(super) fn gone(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::GONE,
            code: "session_closed",
            message: msg.into(),
        }
    }

    pub(super) fn internal(msg: impl Into<String>) -> Self {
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
pub(super) enum WeightSelector {
    Current,
    Base,
    Snapshot(String),
}

pub(super) fn parse_weight_selector(raw: &str) -> Result<WeightSelector, TrainApiError> {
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

pub(super) fn validate_identifier(raw: &str, label: &str) -> Result<(), TrainApiError> {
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

pub(super) fn parse_quant_mode(raw: &str, group_size: u32) -> Result<BaseQuantMode, TrainApiError> {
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

pub(super) fn validate_raw_path_str(raw: &str, field: &str) -> Result<PathBuf, TrainApiError> {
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

pub(super) fn preset_repo_id(raw: &str) -> Option<&str> {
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
pub(super) fn resolve_output_dir(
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
