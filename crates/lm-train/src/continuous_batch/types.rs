//! Public configuration, request/response types, and bucket selection for
//! [`super::ContinuousBatchEngine`] (`clade:RFC-172`, `clade:DES-581`).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::{
    paged_kv::{KvCacheDType, PagedKvStats},
    sampler::SamplingParams,
};

/// Tensor-Core-aligned decode batch buckets for `tensa-cuda` `GraphCache` capture/replay.
///
/// Fine-grained buckets below `32` (`6, 12, 24`) cut tail dummy-pad waste when concurrent requests
/// finish staggered, while every bucket `>= 32` is a multiple of 32 (and `>= 256` a multiple of
/// 64) to match Ampere/Hopper/Blackwell Tensor Core tiles with `< 12.5%` pad waste.
pub const DECODE_BATCH_BUCKETS: &[usize] = &[
    1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768,
    896, 1024,
];

/// Maximum concurrent sequences supported by [`super::ContinuousBatchEngine`].
pub const MAX_SUPPORTED_SEQS: usize = 1024;
pub(super) const MAX_DEQUANT_SCRATCH_BYTES: usize = 192 * 1024 * 1024;
pub(super) const INVARIANT_AUDIT_INTERVAL: u64 = 1_000;

/// Configuration for [`super::ContinuousBatchEngine`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContinuousBatchConfig {
    /// Maximum concurrent sequences in flight (`1..=1024`, default `256`).
    pub max_num_seqs: usize,
    /// Maximum packed tokens processed in a single Chunked Prefill step (default `4096`).
    pub max_num_batched_tokens: usize,
    /// Maximum sequence length (`prompt + completion`) supported per request.
    pub max_model_len: usize,
    /// Fraction of GPU working-set memory allocated to model + KV cache (`0.05..=0.98`, default
    /// `0.88`).
    pub gpu_memory_utilization: f32,
    /// Physical KV-cache precision (`Bf16` default, or `Fp8E4M3`).
    pub kv_dtype: KvCacheDType,
    /// Enable BLAKE3-128 [`crate::RadixPrefixCache`] sharing across prompts (default `true`).
    pub enable_prefix_cache: bool,
    /// Pad decode batch sizes to [`DECODE_BATCH_BUCKETS`] for CUDA Graph capture/replay.
    pub enable_cuda_graph_buckets: bool,
    /// Enable 1-step asynchronous double-buffered GPU/CPU decode overlap with on-device token
    /// chaining (`decode_out_ids[t] -> embed_lookup[t+1]`) so CPU readback, callback dispatch, and
    /// slot preparation overlap with GPU execution (default `true`).
    #[serde(default = "default_true")]
    pub enable_async_overlap: bool,
    /// Optional explicit physical KV block count override (useful for tests or bounded servers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explicit_num_blocks: Option<usize>,
}

const fn default_true() -> bool {
    true
}

impl Default for ContinuousBatchConfig {
    fn default() -> Self {
        Self {
            max_num_seqs: 256,
            max_num_batched_tokens: 4096,
            max_model_len: 4096,
            gpu_memory_utilization: 0.88,
            kv_dtype: KvCacheDType::Bf16,
            enable_prefix_cache: true,
            enable_cuda_graph_buckets: true,
            enable_async_overlap: true,
            explicit_num_blocks: None,
        }
    }
}

/// Terminal stop reason for a [`CompletedRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FinishReason {
    /// Hit one of `SamplingParams::stop_token_ids`.
    Stop,
    /// Reached `SamplingParams::max_new_tokens` or `max_model_len`.
    Length,
    /// Cancelled before completion via [`ContinuousBatchEngine::cancel`].
    Cancelled,
}

impl FinishReason {
    /// OpenAI-compatible string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One inference request submitted to [`ContinuousBatchEngine`].
#[derive(Debug, Clone)]
pub struct BatchRequest {
    /// Tokenized prompt IDs (must be non-empty).
    pub prompt_ids: Vec<u32>,
    /// Per-request sampling parameters.
    pub params: SamplingParams,
    /// Deterministic RNG seed for stochastic sampling.
    pub seed: u64,
}

/// Completed generation output produced by [`ContinuousBatchEngine`].
#[derive(Debug, Clone)]
pub struct CompletedRequest {
    /// Monotonic engine request ID returned by [`ContinuousBatchEngine::submit`].
    pub request_id: u64,
    /// Original prompt token IDs.
    pub prompt_ids: Vec<u32>,
    /// Generated completion token IDs (includes stop token when `finish_reason == Stop`,
    /// matching [`crate::CausalLmInferenceEngine`] semantics).
    pub completion_ids: Vec<u32>,
    /// Number of prompt tokens served directly from [`crate::RadixPrefixCache`].
    pub cached_prompt_tokens: usize,
    /// Terminal stop reason.
    pub finish_reason: FinishReason,
}

/// Engine telemetry snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContinuousBatchStats {
    /// Requests waiting for admission.
    pub waiting_requests: usize,
    /// Requests currently in Chunked Prefill.
    pub prefilling_requests: usize,
    /// Requests currently in autoregressive Decode.
    pub decoding_requests: usize,
    /// Total completed requests so far.
    pub completed_requests: u64,
    /// Total generated completion tokens across all requests.
    pub total_generated_tokens: u64,
    /// Total decode steps executed.
    pub decode_steps: u64,
    /// Decode steps launched asynchronously while the preceding GPU step was still in flight.
    pub async_overlap_steps: u64,
    /// Total prefill steps executed.
    pub prefill_steps: u64,
    /// Number of sequences preempted under extreme KV pressure.
    pub preemptions: u64,
    /// Underlying KV pool & prefix cache statistics.
    pub kv: PagedKvStats,
}

/// bucketing is enabled.
#[must_use]
pub fn select_decode_bucket(active_b: usize, max_num_seqs: usize, bucketed: bool) -> usize {
    if active_b == 0 {
        return 0;
    }
    if !bucketed {
        return active_b.min(max_num_seqs);
    }
    for &b in DECODE_BATCH_BUCKETS {
        if b >= active_b && b <= max_num_seqs {
            return b;
        }
    }
    max_num_seqs
}
