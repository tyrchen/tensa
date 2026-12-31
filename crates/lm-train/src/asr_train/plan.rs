use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::spec::AutAsrModelSpec;
use crate::{multimodal::MultimodalWrapperConfig, recipe_v2::SubmodulePolicy};

/// Static zero-GPU training plan for `AuT` multimodal ASR fine-tuning (`--plan` / `--dry-run`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrTrainPlan {
    /// Architecture tag (`aut-asr`).
    pub arch: String,
    /// Model type string from `config.json`.
    pub model_type: String,
    /// Encoder submodule policy.
    pub encoder_policy: SubmodulePolicy,
    /// Projector submodule policy.
    pub projector_policy: SubmodulePolicy,
    /// LLM submodule policy.
    pub llm_policy: SubmodulePolicy,
    /// Total encoder parameters.
    pub encoder_total_params: usize,
    /// Trainable encoder parameters under `encoder_policy`.
    pub encoder_trainable_params: usize,
    /// Total projector parameters.
    pub projector_total_params: usize,
    /// Trainable projector parameters under `projector_policy`.
    pub projector_trainable_params: usize,
    /// Trainable LLM adapter/head parameters under `llm_policy`.
    pub llm_trainable_params: usize,
    /// Total trainable parameters across all submodules.
    pub total_trainable_params: usize,
    /// Number of training examples.
    pub num_examples: usize,
    /// Number of epochs.
    pub epochs: usize,
    /// Estimated total optimizer steps.
    pub total_steps: usize,
    /// Estimated peak memory in bytes.
    pub estimated_peak_bytes: usize,
}

impl AutAsrTrainPlan {
    /// Formats a concise human-readable plan table for CLI output.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn format_table(&self) -> String {
        let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
        format!(
            "tensa train asr plan | arch={} | model_type={}\n  Policies         : encoder={:?}, \
             projector={:?}, llm={:?}\n  Encoder params   : {:.2} M trainable / {:.2} M total\n  \
             Projector params : {:.2} M trainable / {:.2} M total\n  LLM head params  : {:.2} M \
             trainable\n  Total trainable  : {:.2} M | examples={} | epochs={} | steps={}\n  Est. \
             peak memory : {:.1} MiB\n",
            self.arch,
            self.model_type,
            self.encoder_policy,
            self.projector_policy,
            self.llm_policy,
            self.encoder_trainable_params as f64 / 1e6,
            self.encoder_total_params as f64 / 1e6,
            self.projector_trainable_params as f64 / 1e6,
            self.projector_total_params as f64 / 1e6,
            self.llm_trainable_params as f64 / 1e6,
            self.total_trainable_params as f64 / 1e6,
            self.num_examples,
            self.epochs,
            self.total_steps,
            mib(self.estimated_peak_bytes),
        )
    }
}

fn linear_policy_trainable(in_d: usize, out_d: usize, pol: SubmodulePolicy, rank: usize) -> usize {
    let r = rank.max(1);
    match pol {
        SubmodulePolicy::Freeze => 0,
        SubmodulePolicy::Lora => r * in_d + out_d * r,
        SubmodulePolicy::Dora => r * in_d + out_d * r + out_d,
        SubmodulePolicy::Full | SubmodulePolicy::Qat => in_d.saturating_mul(out_d),
    }
}

/// Computes a zero-GPU static plan for [`super::AutAsrTrainer`].
#[must_use]
pub fn estimate_aut_asr_plan(
    spec: &AutAsrModelSpec,
    wrapper_cfg: &MultimodalWrapperConfig,
    num_examples: usize,
    epochs: usize,
    batch_size: usize,
) -> AutAsrTrainPlan {
    let a = &spec.audio;
    let f_out = a.num_mel_bins.div_ceil(2).div_ceil(2).div_ceil(2);
    let cnn_params = a.cnn_channels * 9
        + 2 * a.cnn_channels * a.cnn_channels * 9
        + a.cnn_channels * f_out * a.d_model;
    let layer_total = 4 * a.d_model * a.d_model + 2 * a.d_model * a.ffn_dim;
    let encoder_total_params = cnn_params + layer_total.saturating_mul(a.num_layers);

    let r = wrapper_cfg.adapter_rank.max(1);
    let ep = wrapper_cfg.encoder_policy;
    let enc_cnn_train = if matches!(ep, SubmodulePolicy::Full | SubmodulePolicy::Qat) {
        a.cnn_channels * 9 + 2 * a.cnn_channels * a.cnn_channels * 9
    } else {
        0
    };
    let enc_conv_out_train = linear_policy_trainable(a.cnn_channels * f_out, a.d_model, ep, r);
    let enc_layer_train = 4 * linear_policy_trainable(a.d_model, a.d_model, ep, r)
        + linear_policy_trainable(a.d_model, a.ffn_dim, ep, r)
        + linear_policy_trainable(a.ffn_dim, a.d_model, ep, r);
    let encoder_trainable_params =
        enc_cnn_train + enc_conv_out_train + enc_layer_train.saturating_mul(a.num_layers);

    let projector_total_params = a.d_model * a.d_model + a.d_model * spec.llm_hidden_size;
    let pp = wrapper_cfg.projector_policy;
    let projector_trainable_params = linear_policy_trainable(a.d_model, a.d_model, pp, r)
        + linear_policy_trainable(a.d_model, spec.llm_hidden_size, pp, r);
    let llm_trainable_params = linear_policy_trainable(
        spec.llm_hidden_size,
        spec.llm_vocab_size,
        wrapper_cfg.llm_policy,
        r,
    );
    let total_trainable_params =
        encoder_trainable_params + projector_trainable_params + llm_trainable_params;

    let steps_per_epoch = num_examples.max(1).div_ceil(batch_size.max(1));
    let total_steps = steps_per_epoch.saturating_mul(epochs.max(1));
    let base_bytes = (encoder_total_params
        + projector_total_params
        + spec.llm_hidden_size.saturating_mul(spec.llm_vocab_size))
    .saturating_mul(2);
    let train_bytes = total_trainable_params.saturating_mul(16);
    let estimated_peak_bytes = base_bytes
        .saturating_add(train_bytes)
        .saturating_add(64 * 1024 * 1024);

    AutAsrTrainPlan {
        arch: "aut-asr".to_owned(),
        model_type: spec.model_type.clone(),
        encoder_policy: wrapper_cfg.encoder_policy,
        projector_policy: wrapper_cfg.projector_policy,
        llm_policy: wrapper_cfg.llm_policy,
        encoder_total_params,
        encoder_trainable_params,
        projector_total_params,
        projector_trainable_params,
        llm_trainable_params,
        total_trainable_params,
        num_examples,
        epochs,
        total_steps,
        estimated_peak_bytes,
    }
}

/// Training hyperparameters for [`super::AutAsrTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrTrainConfig {
    /// Multimodal submodule policy & LR-scale configuration.
    pub wrapper: MultimodalWrapperConfig,
    /// Peak AdamW learning rate.
    pub lr: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// KL-to-base anchor coefficient (`0.0` disables; `0.1` prevents catastrophic forgetting).
    pub kl_coef: f32,
    /// Training epochs.
    pub epochs: usize,
    /// Global gradient clip norm (`<= 0.0` disables).
    pub max_grad_norm: f32,
    /// Optional warm-start adapter directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_adapter: Option<PathBuf>,
}

impl Default for AutAsrTrainConfig {
    fn default() -> Self {
        Self {
            wrapper: MultimodalWrapperConfig::default(),
            lr: 1e-3,
            weight_decay: 0.01,
            kl_coef: 0.1,
            epochs: 5,
            max_grad_norm: 1.0,
            init_adapter: None,
        }
    }
}

/// Per-epoch metrics reported by [`super::AutAsrTrainer::fit`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrEpochMetrics {
    /// 1-based epoch index.
    pub epoch: usize,
    /// Total epochs.
    pub total_epochs: usize,
    /// Mean total loss (`ce_loss + kl_coef * kl_loss`).
    pub total_loss: f32,
    /// Mean cross-entropy loss.
    pub ce_loss: f32,
    /// Mean KL-to-base divergence loss.
    pub kl_loss: f32,
    /// Token argmax accuracy (`0.0..=1.0`).
    pub token_accuracy: f32,
    /// Learning rate used in this epoch.
    pub lr: f32,
}

/// Export metadata returned by [`super::AutAsrTrainer::export_safetensors`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrExportReport {
    /// Exported weight file (`adapter_model.safetensors` or `model.safetensors`).
    pub weights_file: String,
    /// Number of tensors serialized.
    pub tensor_count: usize,
    /// Total serialized parameter count.
    pub total_params: usize,
    /// BLAKE3 digest of the serialized Safetensors file.
    pub blake3_hex: String,
}
