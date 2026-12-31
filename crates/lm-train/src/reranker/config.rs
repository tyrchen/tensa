use serde::{Deserialize, Serialize};

use crate::{
    config::CausalLmConfig,
    error::{LmTrainError, Result},
};

/// Architecture & QAT configuration for [`super::BidirectionalRerankerModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerConfig {
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Hidden size `D`.
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate width.
    pub intermediate_size: usize,
    /// Number of bidirectional Transformer encoder layers.
    pub num_layers: usize,
    /// Query attention head count `H_q`.
    pub num_attention_heads: usize,
    /// Key/value attention head count `H_kv` (`H_q % H_kv == 0`).
    pub num_key_value_heads: usize,
    /// Per-head dimension `D_h` (even for 1D RoPE).
    pub head_dim: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// 1D RoPE base frequency.
    pub rope_theta: f64,
    /// Enable per-head Q/K RMSNorm (Qwen3 style).
    pub has_qk_norm: bool,
    /// Maximum packed sequence length in tokens.
    pub max_seq_len: usize,
    /// Optional Group-STE QAT bit width (`Some(4)` or `Some(8)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qat_bits: Option<u32>,
    /// Group-STE QAT group size (`32`, `64`, or `128`).
    #[serde(default = "default_qat_group_size")]
    pub qat_group_size: u32,
    /// Optional explicit token ID inserted before every candidate span as its pooling marker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_marker_token_id: Option<u32>,
}

const fn default_qat_group_size() -> u32 {
    64
}

impl RerankerConfig {
    /// Derives a [`RerankerConfig`] from a HuggingFace [`CausalLmConfig`], optionally truncating
    /// to `num_layers` bidirectional layers and enabling Group-STE QAT.
    #[must_use]
    pub fn from_causal_lm_config(
        cfg: &CausalLmConfig,
        num_layers: Option<usize>,
        max_seq_len: usize,
        qat_bits: Option<u32>,
        qat_group_size: u32,
    ) -> Self {
        let layers = num_layers
            .filter(|&n| n > 0)
            .map_or(cfg.num_hidden_layers, |n| n.min(cfg.num_hidden_layers))
            .max(1);
        Self {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_layers: layers,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            has_qk_norm: cfg.has_qk_norm,
            max_seq_len: max_seq_len.max(16),
            qat_bits,
            qat_group_size,
            candidate_marker_token_id: cfg.bos_token_id,
        }
    }

    /// Validates all architectural and QAT invariants.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid dimensions or QAT settings.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size < 2
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(2)
        {
            return Err(LmTrainError::Config(format!(
                "invalid RerankerConfig: vocab={}, hidden={}, inter={}, layers={}, hq={}, hkv={}, \
                 hd={}",
                self.vocab_size,
                self.hidden_size,
                self.intermediate_size,
                self.num_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim
            )));
        }
        if let Some(bits) = self.qat_bits {
            if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
                return Err(LmTrainError::Config(format!(
                    "unsupported reranker qat_bits={bits} (expected 2, 3, 4, 6, or 8)"
                )));
            }
            if !matches!(self.qat_group_size, 32 | 64 | 128) {
                return Err(LmTrainError::Config(format!(
                    "unsupported reranker qat_group_size={} (expected 32, 64, or 128)",
                    self.qat_group_size
                )));
            }
        }
        Ok(())
    }
}

/// Export report returned by [`super::BidirectionalRerankerModel::export_safetensors`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerExportReport {
    /// Number of exported tensors.
    pub tensor_count: usize,
    /// Total scalar parameters exported.
    pub total_params: usize,
    /// BLAKE3 digest of `model.safetensors`.
    pub blake3_hex: String,
}

/// Hyperparameters for [`super::RerankerTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerTrainConfig {
    /// Training epochs.
    pub epochs: usize,
    /// Groups per optimizer step.
    pub batch_size: usize,
    /// Peak AdamW learning rate.
    pub lr: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Global L2 gradient clipping threshold (`<= 0` disables).
    pub max_grad_norm: f32,
    /// Weight on listwise hard-label cross-entropy.
    pub ce_weight: f32,
    /// Weight on optional teacher-score KL divergence (`0.0` disables).
    pub teacher_kl_weight: f32,
    /// Softmax temperature `T > 0` for teacher KL divergence.
    pub teacher_temperature: f32,
    /// Residual weight for optional input `base_scores`.
    pub base_score_weight: f32,
    /// Learning-rate multiplier applied to the fresh scalar `score_head.*` parameters (`>= 1.0`).
    #[serde(default = "default_head_lr_mult")]
    pub head_lr_mult: f32,
    /// Fraction of total training steps (`0.0..=1.0`) to train in full BF16 before enabling
    /// Group-STE QAT fake-quantization (`0.0` enables QAT from step 0).
    #[serde(default)]
    pub qat_start_frac: f32,
    /// Fraction of total training steps (`0.0..=0.5`) used for linear LR warmup.
    #[serde(default = "default_warmup_frac")]
    pub warmup_frac: f32,
}

const fn default_head_lr_mult() -> f32 {
    1.0
}

const fn default_warmup_frac() -> f32 {
    0.05
}

impl Default for RerankerTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 3,
            batch_size: 4,
            lr: 1e-4,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            ce_weight: 1.0,
            teacher_kl_weight: 0.0,
            teacher_temperature: 1.0,
            base_score_weight: 0.0,
            head_lr_mult: default_head_lr_mult(),
            qat_start_frac: 0.0,
            warmup_frac: default_warmup_frac(),
        }
    }
}

/// Per-epoch evaluation & training metrics emitted by [`super::RerankerTrainer`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerEpochMetrics {
    /// 1-based epoch number.
    pub epoch: usize,
    /// Total epochs.
    pub total_epochs: usize,
    /// Mean listwise training loss.
    pub train_loss: f32,
    /// Training Top-1 accuracy (`0.0..=1.0`).
    pub train_top1: f32,
    /// Training Mean Reciprocal Rank (`0.0..=1.0`).
    pub train_mrr: f32,
    /// Optional validation loss.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_loss: Option<f32>,
    /// Optional validation Top-1 accuracy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_top1: Option<f32>,
    /// Optional validation MRR.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_mrr: Option<f32>,
    /// Learning rate for this epoch.
    pub lr: f32,
}

/// Evaluation summary for a set of candidate groups.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerEvalMetrics {
    /// Mean listwise cross-entropy loss.
    pub mean_loss: f32,
    /// Top-1 accuracy (`0.0..=1.0`).
    pub top1_acc: f32,
    /// Mean Reciprocal Rank (`0.0..=1.0`).
    pub mrr: f32,
}
