use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::spec::AutAsrModelSpec;
use crate::{multimodal::MultimodalWrapperConfig, recipe_v2::SubmodulePolicy};

/// Serialization dtype for clean unwrapped full/QAT `model.safetensors` exports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AutAsrExportDtype {
    /// Clean IEEE FP16 (`model.safetensors`).
    #[default]
    F16,
    /// Clean BF16 (`model.safetensors`).
    Bf16,
    /// Full FP32 (`model.safetensors`).
    F32,
}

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
    /// Effective encoder/projector QAT bit-width.
    pub encoder_qat_bits: u32,
    /// Effective tied `embed_tokens`/`lm_head` QAT bit-width.
    pub embed_qat_bits: u32,
    /// Effective LLM decoder QAT bit-width.
    pub llm_qat_bits: u32,
    /// QAT group size (`32`, `64`, or `128`).
    pub qat_group_size: u32,
    /// Global optimizer step when STE QAT activates (`0` = immediate).
    pub qat_start_step: u64,
    /// Total encoder parameters.
    pub encoder_total_params: usize,
    /// Trainable encoder parameters under `encoder_policy`.
    pub encoder_trainable_params: usize,
    /// Total projector parameters.
    pub projector_total_params: usize,
    /// Trainable projector parameters under `projector_policy`.
    pub projector_trainable_params: usize,
    /// Total full-depth LLM decoder + embedding parameters.
    pub llm_total_params: usize,
    /// Trainable LLM decoder/adapter/embedding parameters under `llm_policy`.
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
    /// Optional online teacher model path/spec when KD is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_model: Option<String>,
    /// Optional teacher LoRA adapter path folded before KD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_lora: Option<String>,
    /// Online teacher KL distillation weight (`0.0` disables).
    #[serde(default)]
    pub kd_kl_coef: f32,
    /// Top-K width for online teacher logit KL distillation.
    #[serde(default)]
    pub kd_topk: usize,
    /// Softmax temperature `T` for online teacher KL distillation.
    #[serde(default)]
    pub kd_temp: f32,
}

impl AutAsrTrainPlan {
    /// Optional cap on total optimizer steps (`--max-steps`).
    pub fn with_max_steps(mut self, max_steps: Option<usize>) -> Self {
        if let Some(m) = max_steps
            && m > 0
        {
            self.total_steps = self.total_steps.min(m);
        }
        self
    }

    /// Attaches optional cross-model teacher distillation metadata to this plan.
    #[must_use]
    pub fn with_kd_plan(
        mut self,
        teacher_model: Option<String>,
        teacher_lora: Option<String>,
        kd_kl_coef: f32,
        kd_topk: usize,
        kd_temp: f32,
    ) -> Self {
        self.teacher_model = teacher_model;
        self.teacher_lora = teacher_lora;
        self.kd_kl_coef = kd_kl_coef;
        self.kd_topk = kd_topk;
        self.kd_temp = kd_temp;
        self
    }

    /// Formats a concise human-readable plan table for CLI output.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn format_table(&self) -> String {
        let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
        let qat_line = if matches!(self.encoder_policy, SubmodulePolicy::Qat)
            || matches!(self.projector_policy, SubmodulePolicy::Qat)
            || matches!(self.llm_policy, SubmodulePolicy::Qat)
        {
            format!(
                "  QAT schedule     : a{}e{}d{} (group_size={}, start_step={})\n",
                self.encoder_qat_bits,
                self.embed_qat_bits,
                self.llm_qat_bits,
                self.qat_group_size,
                self.qat_start_step
            )
        } else {
            String::new()
        };
        let kd_line = if let Some(ref tm) = self.teacher_model {
            let lora_sfx = self
                .teacher_lora
                .as_deref()
                .map_or(String::new(), |l| format!(" + lora={l}"));
            format!(
                "  Teacher KD       : {tm}{lora_sfx} (kl_coef={:.3}, topk={}, temp={:.2})\n",
                self.kd_kl_coef, self.kd_topk, self.kd_temp
            )
        } else {
            String::new()
        };
        format!(
            "tensa train asr plan | arch={} | model_type={}\n  Policies         : encoder={:?}, \
             projector={:?}, llm={:?}\n{qat_line}{kd_line}  Encoder params   : {:.2} M trainable \
             / {:.2} M total\n  Projector params : {:.2} M trainable / {:.2} M total\n  LLM \
             params       : {:.2} M trainable / {:.2} M total\n  Total trainable  : {:.2} M | \
             examples={} | epochs={} | steps={}\n  Est. peak memory : {:.1} MiB\n",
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
            self.llm_total_params as f64 / 1e6,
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

    // Full-depth Qwen3 causal decoder + tied (or untied) embed_tokens / lm_head.
    let d = spec.llm_hidden_size;
    let q_dim = spec.llm_num_attention_heads * spec.llm_head_dim;
    let kv_dim = spec.llm_num_key_value_heads * spec.llm_head_dim;
    let inter = spec.llm_intermediate_size;
    let emb_params = spec.llm_vocab_size.saturating_mul(d);
    let head_params = if spec.tie_word_embeddings {
        0
    } else {
        emb_params
    };
    let dec_layer_total = d * q_dim + 2 * d * kv_dim + q_dim * d + 3 * d * inter;
    let llm_total_params =
        emb_params + head_params + dec_layer_total.saturating_mul(spec.llm_num_layers);

    let lp = wrapper_cfg.llm_policy;
    let dec_layer_train = linear_policy_trainable(d, q_dim, lp, r)
        + 2 * linear_policy_trainable(d, kv_dim, lp, r)
        + linear_policy_trainable(q_dim, d, lp, r)
        + 2 * linear_policy_trainable(d, inter, lp, r)
        + linear_policy_trainable(inter, d, lp, r);
    let emb_train = if matches!(lp, SubmodulePolicy::Full | SubmodulePolicy::Qat) {
        emb_params
    } else {
        0
    };
    let untied_head_train = if spec.tie_word_embeddings {
        0
    } else {
        linear_policy_trainable(d, spec.llm_vocab_size, lp, r)
    };
    let llm_trainable_params =
        emb_train + untied_head_train + dec_layer_train.saturating_mul(spec.llm_num_layers);

    let total_trainable_params =
        encoder_trainable_params + projector_trainable_params + llm_trainable_params;

    let steps_per_epoch = num_examples.max(1).div_ceil(batch_size.max(1));
    let total_steps = steps_per_epoch.saturating_mul(epochs.max(1));
    let base_bytes =
        (encoder_total_params + projector_total_params + llm_total_params).saturating_mul(2);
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
        encoder_qat_bits: wrapper_cfg.effective_encoder_qat_bits(),
        embed_qat_bits: wrapper_cfg.effective_embed_qat_bits(),
        llm_qat_bits: wrapper_cfg.effective_llm_qat_bits(),
        qat_group_size: wrapper_cfg.qat_group_size,
        qat_start_step: wrapper_cfg.qat_start_step,
        encoder_total_params,
        encoder_trainable_params,
        projector_total_params,
        projector_trainable_params,
        llm_total_params,
        llm_trainable_params,
        total_trainable_params,
        num_examples,
        epochs,
        total_steps,
        estimated_peak_bytes,
        teacher_model: None,
        teacher_lora: None,
        kd_kl_coef: 0.0,
        kd_topk: 64,
        kd_temp: 2.0,
    }
}

/// Training hyperparameters for [`super::AutAsrTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrTrainConfig {
    /// Multimodal submodule policy, per-submodule QAT bit-widths, and LR-scale configuration.
    pub wrapper: MultimodalWrapperConfig,
    /// Peak AdamW learning rate.
    pub lr: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Self-KL anchor coefficient when no external teacher is attached (`0.0` disables).
    pub kl_coef: f32,
    /// Training epochs.
    pub epochs: usize,
    /// Gradient accumulation micro-steps per optimizer step (default `1`).
    #[serde(default = "default_grad_accum")]
    pub grad_accum: usize,
    /// Optional hard cap on total optimizer steps across all epochs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<usize>,
    /// Linear LR warmup optimizer steps before cosine decay (default `0`).
    #[serde(default)]
    pub warmup_steps: usize,
    /// Step-level `@@colt-metric` callback cadence in optimizer steps (default `10`).
    #[serde(default = "default_log_every")]
    pub log_every: usize,
    /// Global gradient clip norm (`<= 0.0` disables).
    pub max_grad_norm: f32,
    /// Optional warm-start adapter directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_adapter: Option<PathBuf>,
    /// Optional frozen multimodal `AuT` teacher directory for cross-model online KD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_model: Option<PathBuf>,
    /// Optional LoRA adapter path folded into `--teacher-model` in FP32 before distillation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_lora: Option<PathBuf>,
    /// Cross-model teacher Top-K KL distillation weight (`(1 - kd_kl_coef) * CE + kd_kl_coef *
    /// T^2 * KL`).
    #[serde(default)]
    pub kd_kl_coef: f32,
    /// Top-K width for teacher logit distillation (default `64`).
    #[serde(default = "default_kd_topk")]
    pub kd_topk: usize,
    /// Softmax temperature `T > 0` for teacher logit distillation (default `2.0`).
    #[serde(default = "default_kd_temp")]
    pub kd_temp: f32,
    /// Export dtype for clean unwrapped full/QAT `model.safetensors` (default `F16`).
    #[serde(default)]
    pub export_dtype: AutAsrExportDtype,
}

const fn default_grad_accum() -> usize {
    1
}

const fn default_log_every() -> usize {
    10
}

const fn default_kd_topk() -> usize {
    64
}

const fn default_kd_temp() -> f32 {
    2.0
}

impl Default for AutAsrTrainConfig {
    fn default() -> Self {
        Self {
            wrapper: MultimodalWrapperConfig::default(),
            lr: 1e-3,
            weight_decay: 0.01,
            kl_coef: 0.1,
            epochs: 5,
            grad_accum: default_grad_accum(),
            max_steps: None,
            warmup_steps: 0,
            log_every: default_log_every(),
            max_grad_norm: 1.0,
            init_adapter: None,
            teacher_model: None,
            teacher_lora: None,
            kd_kl_coef: 0.0,
            kd_topk: default_kd_topk(),
            kd_temp: default_kd_temp(),
            export_dtype: AutAsrExportDtype::F16,
        }
    }
}

/// Per-optimizer-step metrics reported by [`super::AutAsrTrainer::fit_with_callbacks`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrStepMetrics {
    /// 1-based epoch index.
    pub epoch: usize,
    /// Total planned epochs.
    pub total_epochs: usize,
    /// 1-based completed optimizer step within this training run.
    pub step: usize,
    /// Total planned optimizer steps for this training run.
    pub total_steps: usize,
    /// Mean total loss across the gradient accumulation window.
    pub total_loss: f32,
    /// Mean cross-entropy loss over supervised response tokens in this window.
    pub ce_loss: f32,
    /// Mean KL divergence loss (teacher Top-K KL or anchor self-KL) in this window.
    pub kl_loss: f32,
    /// Token argmax accuracy (`0.0..=1.0`) over supervised response tokens in this window.
    pub token_accuracy: f32,
    /// Learning rate applied at this optimizer step.
    pub lr: f32,
    /// Whether delayed STE QAT was active on this optimizer step.
    pub qat_active: bool,
}

/// Per-epoch metrics reported by [`super::AutAsrTrainer::fit`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrEpochMetrics {
    /// 1-based epoch index.
    pub epoch: usize,
    /// Total epochs.
    pub total_epochs: usize,
    /// Cumulative completed optimizer step at the end of this epoch.
    pub step: usize,
    /// Total planned optimizer steps across all epochs.
    pub total_steps: usize,
    /// Mean total loss.
    pub total_loss: f32,
    /// Mean cross-entropy loss over supervised response tokens.
    pub ce_loss: f32,
    /// Mean KL divergence loss (teacher Top-K KL or anchor self-KL).
    pub kl_loss: f32,
    /// Token argmax accuracy (`0.0..=1.0`) over supervised response tokens.
    pub token_accuracy: f32,
    /// Learning rate used in this epoch.
    pub lr: f32,
    /// Whether delayed STE QAT was active on the final step of this epoch.
    pub qat_active: bool,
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

/// Formats a CTTP v1 `@@colt-metric` JSON progress line carrying ASR CE + KL + total loss fields
/// (`phase`, `step`, `total_steps`, `loss`, `ce`, `kl`, `lr`).
#[must_use]
pub fn format_asr_colt_metric_line(
    phase: &str,
    step: usize,
    total_steps: usize,
    loss: f32,
    ce: f32,
    kl: f32,
    lr: f32,
) -> String {
    let mut obj = serde_json::Map::new();
    obj.insert("phase".to_owned(), serde_json::json!(phase));
    obj.insert("step".to_owned(), serde_json::json!(step));
    obj.insert("total_steps".to_owned(), serde_json::json!(total_steps));
    if loss.is_finite() {
        obj.insert("loss".to_owned(), serde_json::json!(loss));
    }
    if ce.is_finite() {
        obj.insert("ce".to_owned(), serde_json::json!(ce));
    }
    if kl.is_finite() {
        obj.insert("kl".to_owned(), serde_json::json!(kl));
    }
    if lr.is_finite() {
        obj.insert("lr".to_owned(), serde_json::json!(lr));
    }
    format!("@@colt-metric {}", serde_json::Value::Object(obj))
}
