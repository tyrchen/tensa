//! VLM model specification, SFT hyperparameters, step/epoch telemetry, and CTTP v1
//! `@@colt-metric` formatter (`vlm_spec.rs`).
#![forbid(unsafe_code)]

use std::{
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use super::{
    vlm_data::VlmDataConfig,
    vlm_image::ImagePreprocessConfig,
    vlm_policy::{VisionArchKind, VisionTowerConfig, VlmSubmoduleConfig},
};
use crate::{
    artifact::ArtifactKind,
    config::{CausalLmConfig, CausalLmFamily},
    error::{LmTrainError, Result},
    fp8_delayed::TrainPrecision,
};

const MAX_CONFIG_BYTES: u64 = 2 * 1024 * 1024;

/// Complete VLM model specification combining vision tower, Causal LM backbone, and vision
/// placeholder token IDs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VlmModelSpec {
    /// Vision architecture family (`Qwen2_5Vl`, `Qwen3Vl`, `Gemma3Siglip`, `PixtralLlava`).
    pub arch: VisionArchKind,
    /// Canonical HuggingFace `model_type` (e.g. `qwen2_5_vl`, `qwen3_vl`, `gemma3`, `pixtral`).
    pub model_type: String,
    /// Vision tower hyperparameters.
    pub vision: VisionTowerConfig,
    /// Causal LM backbone hyperparameters.
    pub llm: CausalLmConfig,
    /// Special placeholder token ID replaced by visual embeddings.
    pub image_token_id: u32,
    /// Optional `<|vision_start|>` boundary token ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_start_token_id: Option<u32>,
    /// Optional `<|vision_end|>` boundary token ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_end_token_id: Option<u32>,
}

impl VlmModelSpec {
    /// Compact deterministic nano preset for fast unit/E2E verification of any VLM architecture.
    #[must_use]
    pub fn nano(arch: VisionArchKind, vocab_size: usize) -> Self {
        let vocab = vocab_size.max(32);
        let vision = match arch {
            VisionArchKind::Qwen2_5Vl => VisionTowerConfig::qwen2_5_vl_nano(),
            VisionArchKind::Qwen3Vl => VisionTowerConfig::qwen3_vl_nano(),
            VisionArchKind::Gemma3Siglip => VisionTowerConfig::gemma3_siglip_nano(),
            VisionArchKind::PixtralLlava => VisionTowerConfig::pixtral_nano(),
        };
        let (family, has_qk_norm, attention_bias, softcap) = match arch {
            VisionArchKind::Qwen2_5Vl => (CausalLmFamily::Qwen2, false, true, None),
            VisionArchKind::Qwen3Vl => (CausalLmFamily::Qwen3, true, false, None),
            VisionArchKind::Gemma3Siglip => (CausalLmFamily::Gemma3, true, false, Some(30.0)),
            VisionArchKind::PixtralLlava => (CausalLmFamily::Mistral, false, false, None),
        };
        let llm = CausalLmConfig {
            model_type: arch.as_str().to_owned(),
            family,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            vocab_size: vocab,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            max_position_embeddings: 1024,
            tie_word_embeddings: true,
            attention_bias,
            has_qk_norm,
            query_pre_attn_scalar: None,
            final_logit_softcapping: softcap,
            layer_specs: Vec::new(),
            bos_token_id: Some(1),
            eos_token_ids: vec![(vocab - 1) as u32],
        };
        let image_token_id = (vocab - 2) as u32;
        let vision_start_token_id = Some((vocab - 4) as u32);
        let vision_end_token_id = Some((vocab - 3) as u32);
        Self {
            arch,
            model_type: arch.as_str().to_owned(),
            vision,
            llm,
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
        }
    }

    /// Parses a [`VlmModelSpec`] from a HuggingFace VLM checkpoint directory containing
    /// `config.json` (`Qwen2.5-VL`, `Qwen3-VL`, `Gemma3`, `Pixtral`, `PaliGemma`, `LLaVA`).
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if `config.json` is missing, oversized, or malformed.
    #[allow(clippy::disallowed_methods)]
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let meta = fs::metadata(&cfg_path).map_err(|e| {
            LmTrainError::Config(format!("failed to read {}: {e}", cfg_path.display()))
        })?;
        if meta.len() > MAX_CONFIG_BYTES {
            return Err(LmTrainError::Config(format!(
                "{} exceeds maximum {MAX_CONFIG_BYTES} bytes",
                cfg_path.display()
            )));
        }
        let raw = fs::read_to_string(&cfg_path)?;
        let root: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            LmTrainError::Config(format!("failed to parse {}: {e}", cfg_path.display()))
        })?;
        Self::from_hf_config_value(&root)
    }

    /// Parses a [`VlmModelSpec`] from a parsed HuggingFace `config.json` JSON value.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid vision or text config fields.
    pub fn from_hf_config_value(root: &serde_json::Value) -> Result<Self> {
        let vision = VisionTowerConfig::from_hf_config_value(root)?;
        let model_type = root
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(vision.arch.as_str())
            .to_owned();

        let text_obj = root.get("text_config").unwrap_or(root);
        let llm = parse_vlm_text_config(text_obj, vision.arch)?;

        let vocab_u32 = u32::try_from(llm.vocab_size).unwrap_or(u32::MAX);
        let get_tok = |keys: &[&str]| -> Option<u32> {
            keys.iter()
                .find_map(|k| root.get(*k).and_then(serde_json::Value::as_u64))
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&id| id < vocab_u32)
        };

        let image_token_id = get_tok(&["image_token_id", "image_token_index", "boi_token_index"])
            .unwrap_or_else(|| vocab_u32.saturating_sub(2));
        let vision_start_token_id =
            get_tok(&["vision_start_token_id", "boi_token_index", "boi_token_id"]);
        let vision_end_token_id =
            get_tok(&["vision_end_token_id", "eoi_token_index", "eoi_token_id"]);

        let spec = Self {
            arch: vision.arch,
            model_type,
            vision,
            llm,
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validates both vision and LLM specs and token IDs.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid dimensions.
    pub fn validate(&self) -> Result<()> {
        self.vision.validate()?;
        if self.llm.hidden_size == 0
            || self.llm.vocab_size == 0
            || self.llm.num_hidden_layers == 0
            || self.llm.num_attention_heads == 0
            || self.llm.num_key_value_heads == 0
            || self.llm.head_dim == 0
        {
            return Err(LmTrainError::Config(
                "VlmModelSpec LLM dimensions must be > 0".to_owned(),
            ));
        }
        if usize::try_from(self.image_token_id).unwrap_or(usize::MAX) >= self.llm.vocab_size {
            return Err(LmTrainError::Config(format!(
                "VlmModelSpec image_token_id ({}) >= vocab_size ({})",
                self.image_token_id, self.llm.vocab_size
            )));
        }
        Ok(())
    }

    /// Constructs a matching [`VlmDataConfig`] for loading multimodal JSONL datasets.
    #[must_use]
    pub fn data_config(
        &self,
        max_image_pixels: usize,
        max_seq_len: usize,
        max_images_per_example: usize,
    ) -> VlmDataConfig {
        let eos_token_id = self
            .llm
            .eos_token_ids
            .first()
            .copied()
            .unwrap_or_else(|| (self.llm.vocab_size.saturating_sub(1)) as u32);
        VlmDataConfig {
            image: ImagePreprocessConfig::for_vision(
                self.vision.patch_size,
                self.vision.spatial_merge_size,
                max_image_pixels,
            ),
            max_images_per_example: max_images_per_example.max(1),
            max_seq_len: max_seq_len.max(16),
            image_token_id: self.image_token_id,
            vision_start_token_id: self.vision_start_token_id,
            vision_end_token_id: self.vision_end_token_id,
            eos_token_id,
            vocab_size: self.llm.vocab_size,
        }
    }
}

/// Training hyperparameters for [`VlmSftTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct VlmSftConfig {
    /// Per-submodule policies (`Vision`, `Projector`, `LLM`), LR scales, and optional QAT.
    pub submodules: VlmSubmoduleConfig,
    /// Training precision (`Bf16`, `Fp8Delayed`, `Q4`, `Q8`).
    pub precision: TrainPrecision,
    /// Peak AdamW learning rate.
    pub lr: f32,
    /// Decoupled AdamW weight decay (applied only to 2D+ base weights, never norms/biases/LoRA).
    pub weight_decay: f32,
    /// Global L2 gradient clip norm (`<= 0` disables clipping).
    pub max_grad_norm: f32,
    /// Number of training epochs.
    pub epochs: usize,
    /// Micro-batches accumulated per optimizer step (`>= 1`).
    pub grad_accum: usize,
    /// Linear warmup steps before cosine decay.
    pub warmup_steps: usize,
    /// Optional cap on total optimizer steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<usize>,
    /// Enable 8-bit block-quantized AdamW optimizer state (`Q8`).
    pub optimizer_8bit: bool,
    /// Enable per-layer activation gradient checkpointing across Vision & LLM blocks.
    pub grad_checkpoint: bool,
    /// Emit step callback / `@@colt-metric` every `N` optimizer steps.
    pub log_every: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Optional base model identifier recorded in `tensa_artifact.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_id: Option<String>,
}

impl Default for VlmSftConfig {
    fn default() -> Self {
        Self {
            submodules: VlmSubmoduleConfig::default(),
            precision: TrainPrecision::Bf16,
            lr: 1e-4,
            weight_decay: 1e-2,
            max_grad_norm: 1.0,
            epochs: 3,
            grad_accum: 1,
            warmup_steps: 0,
            max_steps: None,
            optimizer_8bit: false,
            grad_checkpoint: false,
            log_every: 1,
            seed: 42,
            base_model_id: None,
        }
    }
}

impl VlmSftConfig {
    /// Validates all training hyperparameters and submodule policies.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid ranges or conflicting precision modes.
    pub fn validate(&self) -> Result<()> {
        self.submodules.validate()?;
        if !self.lr.is_finite() || self.lr <= 0.0 || self.lr > 1.0 {
            return Err(LmTrainError::Config(format!(
                "VLM SFT lr must be finite in (0, 1], got {}",
                self.lr
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(LmTrainError::Config(format!(
                "VLM SFT weight_decay must be finite >= 0, got {}",
                self.weight_decay
            )));
        }
        if !self.max_grad_norm.is_finite() || self.max_grad_norm < 0.0 {
            return Err(LmTrainError::Config(format!(
                "VLM SFT max_grad_norm must be finite >= 0, got {}",
                self.max_grad_norm
            )));
        }
        if self.epochs == 0 {
            return Err(LmTrainError::Config(
                "VLM SFT epochs must be >= 1".to_owned(),
            ));
        }
        if self.grad_accum == 0 {
            return Err(LmTrainError::Config(
                "VLM SFT grad_accum must be >= 1".to_owned(),
            ));
        }
        if self.precision.is_fp8() && self.submodules.qat_bits.is_some() {
            return Err(LmTrainError::Config(
                "Fp8Delayed precision cannot be combined with Group-STE QAT".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Step-level VLM SFT metrics emitted to callbacks and `@@colt-metric` JSON telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VlmStepMetrics {
    /// 1-indexed current epoch.
    pub epoch: usize,
    /// Total planned epochs.
    pub total_epochs: usize,
    /// 1-indexed optimizer step.
    pub step: usize,
    /// Total planned optimizer steps.
    pub total_steps: usize,
    /// Assistant-only SFT cross-entropy loss for this optimizer step.
    pub loss: f32,
    /// Active peak-scaled learning rate.
    pub lr: f32,
    /// Global pre-clip L2 gradient norm.
    pub grad_norm: f32,
    /// Supervised + context tokens processed per second.
    pub tok_per_sec: f64,
    /// Images processed per second.
    pub img_per_sec: f64,
    /// Supervised assistant tokens in this step.
    pub supervised_tokens: usize,
    /// Images processed in this step.
    pub images_seen: usize,
    /// Vision tower policy label (`frozen`, `lora`, `full`).
    pub vision_policy: String,
    /// Projector policy label (`frozen`, `full`, `lora`).
    pub projector_policy: String,
    /// LLM policy label (`lora`, `qlora`, `full`, `fp8_delayed`).
    pub llm_policy: String,
    /// Active precision label (`bf16`, `fp8`, `q4`, `q8`).
    pub precision: String,
    /// Whether delayed Group-STE QAT was active on this step.
    pub qat_active: bool,
}

/// End-of-epoch VLM SFT summary metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VlmEpochMetrics {
    /// 1-indexed epoch number.
    pub epoch: usize,
    /// Total planned epochs.
    pub total_epochs: usize,
    /// Completed global optimizer step.
    pub step: usize,
    /// Total planned optimizer steps.
    pub total_steps: usize,
    /// Mean assistant-only SFT cross-entropy loss across the epoch.
    pub mean_loss: f32,
    /// Final learning rate in this epoch.
    pub lr: f32,
    /// Total supervised assistant tokens processed in this epoch.
    pub tokens_seen: usize,
    /// Total images processed in this epoch.
    pub images_seen: usize,
    /// Elapsed wall-clock seconds for this epoch.
    pub elapsed_secs: f64,
    /// Throughput in tokens/sec.
    pub tok_per_sec: f64,
    /// Throughput in images/sec.
    pub img_per_sec: f64,
}

/// End-to-end report returned by [`VlmSftTrainer::fit`] / [`VlmSftTrainer::fit_with_control`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VlmTrainReport {
    /// Vision architecture family.
    pub arch: VisionArchKind,
    /// HuggingFace `model_type`.
    pub model_type: String,
    /// Completed optimizer steps.
    pub steps_completed: usize,
    /// Completed epochs.
    pub epochs_completed: usize,
    /// Loss recorded on step 1.
    pub initial_loss: f32,
    /// Loss recorded on the final step.
    pub final_loss: f32,
    /// Total supervised assistant tokens processed.
    pub total_supervised_tokens: usize,
    /// Total images processed.
    pub total_images: usize,
    /// Total trainable scalar parameters.
    pub trainable_params: usize,
    /// Active vision policy label.
    pub vision_policy: String,
    /// Active projector policy label.
    pub projector_policy: String,
    /// Active LLM policy label.
    pub llm_policy: String,
    /// Active precision label.
    pub precision: String,
    /// Total FP8 GEMM calls executed (hardware + emulated).
    pub fp8_gemms: u64,
    /// Total elapsed wall-clock seconds.
    pub elapsed_secs: f64,
    /// Per-epoch metrics history.
    pub history: Vec<VlmEpochMetrics>,
}

/// Summary returned by [`VlmSftTrainer::export_artifact`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VlmExportReport {
    /// Output directory path.
    pub out_dir: PathBuf,
    /// Primary Safetensors filename (`adapter_model.safetensors` or `model.safetensors`).
    pub weights_file: String,
    /// Number of tensors written to Safetensors.
    pub tensor_count: usize,
    /// Total scalar parameters exported.
    pub exported_params: usize,
    /// Sealed artifact schema (`"tensa.artifact/1"`).
    pub manifest_schema: String,
    /// Artifact kind recorded in `tensa_artifact.json`.
    pub artifact_kind: ArtifactKind,
    /// Number of files hashed inside `tensa_artifact.json`.
    pub manifest_files: usize,
}

/// Formats a CTTP v1 `@@colt-metric` JSON telemetry line for VLM SFT progress tracking.
#[must_use]
pub fn format_vlm_colt_metric_line(phase: &str, m: &VlmStepMetrics) -> String {
    let payload = serde_json::json!({
        "phase": phase,
        "step": m.step,
        "total_steps": m.total_steps,
        "epoch": m.epoch,
        "total_epochs": m.total_epochs,
        "loss": m.loss,
        "lr": m.lr,
        "grad_norm": m.grad_norm,
        "tok_per_sec": m.tok_per_sec,
        "img_per_sec": m.img_per_sec,
        "vision_policy": m.vision_policy,
        "projector_policy": m.projector_policy,
        "llm_policy": m.llm_policy,
        "precision": m.precision,
    });
    format!("@@colt-metric {payload}")
}

fn parse_vlm_text_config(text: &serde_json::Value, arch: VisionArchKind) -> Result<CausalLmConfig> {
    let get_u = |k: &str, default: usize| -> usize {
        text.get(k)
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(default)
    };
    let hidden_size = get_u("hidden_size", 2048);
    let num_attention_heads = get_u("num_attention_heads", 16).max(1);
    let num_key_value_heads = get_u("num_key_value_heads", num_attention_heads).max(1);
    let head_dim = get_u("head_dim", hidden_size / num_attention_heads).max(2);
    let intermediate_size = get_u("intermediate_size", hidden_size * 4);
    let num_hidden_layers = get_u("num_hidden_layers", 24).max(1);
    let vocab_size = get_u("vocab_size", 151_936).max(32);
    let rms_norm_eps = text
        .get("rms_norm_eps")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(1e-6) as f32;
    let rope_theta = text
        .get("rope_theta")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(1_000_000.0);
    let max_position_embeddings = get_u("max_position_embeddings", 32_768).max(64);
    let tie_word_embeddings = text
        .get("tie_word_embeddings")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);

    let raw_mt = text
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or(arch.as_str());
    let (family, default_qk_norm, default_bias) = match arch {
        VisionArchKind::Qwen2_5Vl => (CausalLmFamily::Qwen2, false, true),
        VisionArchKind::Qwen3Vl => (CausalLmFamily::Qwen3, true, false),
        VisionArchKind::Gemma3Siglip => (CausalLmFamily::Gemma3, true, false),
        VisionArchKind::PixtralLlava => (CausalLmFamily::Mistral, false, false),
    };
    let eos_token_ids = match text.get("eos_token_id") {
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .into_iter()
            .collect(),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_u64().and_then(|u| u32::try_from(u).ok()))
            .collect(),
        _ => vec![(vocab_size - 1) as u32],
    };

    Ok(CausalLmConfig {
        model_type: raw_mt.to_owned(),
        family,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        vocab_size,
        rms_norm_eps,
        rope_theta,
        max_position_embeddings,
        tie_word_embeddings,
        attention_bias: text
            .get("attention_bias")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(default_bias),
        has_qk_norm: text
            .get("use_qk_norm")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(default_qk_norm),
        query_pre_attn_scalar: text
            .get("query_pre_attn_scalar")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32),
        final_logit_softcapping: text
            .get("final_logit_softcapping")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32),
        layer_specs: Vec::new(),
        bos_token_id: text
            .get("bos_token_id")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| u32::try_from(v).ok()),
        eos_token_ids,
    })
}
