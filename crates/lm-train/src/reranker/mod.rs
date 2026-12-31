//! Generic Bidirectional Cross-Encoder / Listwise Candidate Reranker (`tensa-lm-train`).
//!
//! Implements a Qwen3-compatible Transformer encoder stack with **unmasked bidirectional
//! self-attention** (`sdpa_general(..., is_causal = false)`), candidate-slot marker pooling, and a
//! scalar linear scoring head:
//! - Listwise cross-entropy over `K` packed candidates (`gold_idx`)
//! - Optional teacher-score KL divergence (`teacher_scores`, temperature `T`)
//! - Optional residual base-score fusion (`base_scores * base_score_weight`)
//! - Optional Group-STE QAT (`fake_quantize_group_ste`, `4` or `8` bit `MlxAffine`)
//! - Pretrained backbone initialization with optional layer truncation (`num_layers`)
//! - Strict Safetensors export & round-trip reload (`model.safetensors` + `reranker_config.json`).
#![forbid(unsafe_code)]

mod config;
mod data;
mod model;
#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod tests;
mod trainer;

pub use config::{
    RerankerConfig, RerankerEpochMetrics, RerankerEvalMetrics, RerankerExportReport,
    RerankerTrainConfig,
};
pub use data::{
    RerankerGroupRecord, TokenizedRerankerGroup, load_reranker_jsonl,
    load_reranker_jsonl_with_model_dir, load_reranker_records_jsonl, tokenize_reranker_group,
};
pub use model::BidirectionalRerankerModel;
pub use trainer::RerankerTrainer;

use crate::error::LmTrainError;

fn map_ag(e: tensa_autograd::AutogradError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_t(e: tensa_tensor::TensorError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_nn(e: tensa_nn::NnError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_opt(e: tensa_optim::OptimError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}
