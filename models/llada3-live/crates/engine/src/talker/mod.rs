//! Native Metal / CUDA 28-layer Qwen3 Talker Backbone + 19-layer Temporal Codebook MTP +
//! FeedbackRouter + Scheme-2 FP32 RoPE Delta KV Reindex engine (`clade:RFC-175`, `clade:DES-598`,
//! `clade:PLAN-147`).
//!
//! Executes each 80 ms speech frame (`12.5 Hz`) in a single-submission GPU path using
//! `SharedInferOps` (`qk_norm_rope_scatter_kv`, `causal_gqa_attn`), `SharedMlaOps` (interleaved
//! RoPE & elementwise sigmoid attention gating), and `SharedRopeShiftOps` (Scheme-2 Anchor+Recent
//! KV eviction with FP32 RoPE delta rotation).
#![forbid(unsafe_code)]

mod backbone;
mod cache;
mod engine;
mod mtp;
mod sampling;

pub use cache::TalkerCache;
pub use engine::TalkerEngine;
pub use sampling::{TalkerFrameResult, TalkerSamplingConfig, make_talker_rng};
