//! Unified [`TrainableBackbone`] Registry covering all 11+ Tensa Model Families
//! (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.2).
//!
//! Covers:
//! 1. `Qwen2` (Qwen2 / Qwen2.5 / DeepSeek-R1-Distill-Qwen)
//! 2. `Qwen3` (Dense & MoE)
//! 3. `Llama` (Llama 2 / Llama 3 / SmolLM)
//! 4. `Mistral` (Dense & Mixtral)
//! 5. `Gemma`
//! 6. `Gemma2`
//! 7. `Gemma3` (Text + Multimodal)
//! 8. `Gemma4` (Text + VisionTower, `head_dim <= 512`, Partial RoPE, KV-Sharing, PLE, Softcap)
//! 9. `NemotronH` (Hybrid Mamba-2 SSD + `ReLU^2` Grouped-MoE + NoPE GQA + Dense MLP)
//! 10. `Qwen4` (Gated DeltaNet + Hyper-Connections + QSA Sparse Attn + SwiGLU Grouped-MoE + ViT)
//! 11. `Qwen3Asr` (AuT AudioTower + Projector + Qwen3 Causal LM Dual-Site Multimodal)
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensa_autograd::Variable;
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    error::{LmTrainError, Result},
    gemma4_train::Gemma4TrainModel,
    nemotron_train::NemotronTrainModel,
    qwen4_train::Qwen4TrainModel,
};

/// Canonical model family identifier across the unified Tensa training registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackboneFamily {
    /// Qwen2 / Qwen2.5.
    Qwen2,
    /// Qwen3 (Dense & MoE).
    Qwen3,
    /// Llama 2 / Llama 3 / SmolLM.
    Llama,
    /// Mistral / Mixtral.
    Mistral,
    /// Gemma 1.
    Gemma,
    /// Gemma 2.
    Gemma2,
    /// Gemma 3.
    Gemma3,
    /// Gemma 4 (Text + VisionTower).
    Gemma4,
    /// Nemotron-H Hybrid Mamba-2 + MoE + NoPE Attention.
    NemotronH,
    /// Qwen4 (GDN + Hyper-Connections + QSA + MoE + ViT).
    Qwen4,
    /// Qwen3-ASR Multimodal (AuT AudioTower + Qwen3).
    Qwen3Asr,
}

impl BackboneFamily {
    /// All 11 registered model families in canonical order.
    pub const ALL: [Self; 11] = [
        Self::Qwen2,
        Self::Qwen3,
        Self::Llama,
        Self::Mistral,
        Self::Gemma,
        Self::Gemma2,
        Self::Gemma3,
        Self::Gemma4,
        Self::NemotronH,
        Self::Qwen4,
        Self::Qwen3Asr,
    ];

    /// Resolves a HuggingFace `model_type` string into a registered [`BackboneFamily`].
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] for unknown architectures.
    pub fn from_model_type(model_type: &str) -> Result<Self> {
        match model_type.trim().to_ascii_lowercase().as_str() {
            "qwen2" | "qwen2_moe" => Ok(Self::Qwen2),
            "qwen3" | "qwen3_moe" => Ok(Self::Qwen3),
            "llama" | "smollm" | "smollm2" => Ok(Self::Llama),
            "mistral" | "mixtral" => Ok(Self::Mistral),
            "gemma" => Ok(Self::Gemma),
            "gemma2" => Ok(Self::Gemma2),
            "gemma3" | "gemma3_text" => Ok(Self::Gemma3),
            "gemma4" | "gemma4_text" => Ok(Self::Gemma4),
            "nemotron_h" | "nemotron-h" => Ok(Self::NemotronH),
            "qwen4" | "qwen4_moe" | "qwen4_vl" => Ok(Self::Qwen4),
            "qwen3_asr" | "qwen3-asr" => Ok(Self::Qwen3Asr),
            other => Err(LmTrainError::Config(format!(
                "unregistered model_type `{other}` in TrainableBackbone registry"
            ))),
        }
    }

    /// Canonical lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Llama => "llama",
            Self::Mistral => "mistral",
            Self::Gemma => "gemma",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3",
            Self::Gemma4 => "gemma4",
            Self::NemotronH => "nemotron_h",
            Self::Qwen4 => "qwen4",
            Self::Qwen3Asr => "qwen3_asr",
        }
    }

    /// Returns static architectural training capabilities for this family.
    #[must_use]
    pub const fn capabilities(self) -> BackboneCapabilities {
        match self {
            Self::Qwen2 | Self::Llama | Self::Mistral => BackboneCapabilities {
                max_head_dim: 256,
                supports_moe: true,
                supports_kv_sharing: false,
                supports_ssm: false,
                supports_gdn: false,
                supports_multimodal: false,
                supports_softcap: false,
            },
            Self::Qwen3 => BackboneCapabilities {
                max_head_dim: 256,
                supports_moe: true,
                supports_kv_sharing: false,
                supports_ssm: false,
                supports_gdn: false,
                supports_multimodal: false,
                supports_softcap: false,
            },
            Self::Gemma | Self::Gemma2 => BackboneCapabilities {
                max_head_dim: 256,
                supports_moe: false,
                supports_kv_sharing: false,
                supports_ssm: false,
                supports_gdn: false,
                supports_multimodal: false,
                supports_softcap: true,
            },
            Self::Gemma3 => BackboneCapabilities {
                max_head_dim: 256,
                supports_moe: false,
                supports_kv_sharing: false,
                supports_ssm: false,
                supports_gdn: false,
                supports_multimodal: true,
                supports_softcap: true,
            },
            Self::Gemma4 => BackboneCapabilities {
                max_head_dim: 512,
                supports_moe: true,
                supports_kv_sharing: true,
                supports_ssm: false,
                supports_gdn: false,
                supports_multimodal: true,
                supports_softcap: true,
            },
            Self::NemotronH => BackboneCapabilities {
                max_head_dim: 256,
                supports_moe: true,
                supports_kv_sharing: false,
                supports_ssm: true,
                supports_gdn: false,
                supports_multimodal: false,
                supports_softcap: false,
            },
            Self::Qwen4 => BackboneCapabilities {
                max_head_dim: 256,
                supports_moe: true,
                supports_kv_sharing: false,
                supports_ssm: false,
                supports_gdn: true,
                supports_multimodal: true,
                supports_softcap: false,
            },
            Self::Qwen3Asr => BackboneCapabilities {
                max_head_dim: 256,
                supports_moe: false,
                supports_kv_sharing: false,
                supports_ssm: false,
                supports_gdn: false,
                supports_multimodal: true,
                supports_softcap: false,
            },
        }
    }
}

/// Static training capability matrix for a registered [`BackboneFamily`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackboneCapabilities {
    /// Maximum supported per-head attention dimension.
    pub max_head_dim: usize,
    /// Whether zero-sync Grouped-MoE training is supported.
    pub supports_moe: bool,
    /// Whether cross-layer KV-sharing gradient fan-in is supported.
    pub supports_kv_sharing: bool,
    /// Whether Mamba-2 Chunked SSD training is supported.
    pub supports_ssm: bool,
    /// Whether Gated DeltaNet + Hyper-Connections + QSA training is supported.
    pub supports_gdn: bool,
    /// Whether end-to-end multimodal (audio/vision) training is supported.
    pub supports_multimodal: bool,
    /// Whether `final_logit_softcapping` CCE is supported.
    pub supports_softcap: bool,
}

/// Unified interface implemented by trainable model backbones across all registered families.
pub trait TrainableBackbone<B: PrimBackend + TrainBackend>: Send + Sync {
    /// Registered architecture family of this backbone.
    fn family(&self) -> BackboneFamily;

    /// Computes scalar differentiable training loss from token `input_ids: [B, S]` and
    /// `targets: [B, S]` (`I32`).
    ///
    /// # Errors
    /// Propagates forward execution errors.
    fn forward_loss(&self, input_ids: &Tensor<B>, targets: &Tensor<B>) -> Result<Variable<B>>;

    /// Returns all trainable parameters keyed by canonical parameter paths.
    fn named_parameters(&self) -> BTreeMap<String, Parameter<B>>;
}

impl<B: PrimBackend + TrainBackend> TrainableBackbone<B> for Gemma4TrainModel<B> {
    fn family(&self) -> BackboneFamily {
        BackboneFamily::Gemma4
    }

    fn forward_loss(&self, input_ids: &Tensor<B>, targets: &Tensor<B>) -> Result<Variable<B>> {
        Self::forward_loss(self, input_ids, targets)
    }

    fn named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        Self::named_parameters(self)
    }
}

impl<B: PrimBackend + TrainBackend> TrainableBackbone<B> for NemotronTrainModel<B> {
    fn family(&self) -> BackboneFamily {
        BackboneFamily::NemotronH
    }

    fn forward_loss(&self, input_ids: &Tensor<B>, targets: &Tensor<B>) -> Result<Variable<B>> {
        Self::forward_loss(self, input_ids, targets)
    }

    fn named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        Self::named_parameters(self)
    }
}

impl<B: PrimBackend + TrainBackend> TrainableBackbone<B> for Qwen4TrainModel<B> {
    fn family(&self) -> BackboneFamily {
        BackboneFamily::Qwen4
    }

    fn forward_loss(&self, input_ids: &Tensor<B>, targets: &Tensor<B>) -> Result<Variable<B>> {
        Self::forward_loss(self, input_ids, targets)
    }

    fn named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        Self::named_parameters(self)
    }
}

/// Global lookup table for registered trainable model families & capabilities.
#[derive(Debug, Default)]
pub struct BackboneRegistry;

impl BackboneRegistry {
    /// Returns every registered [`BackboneFamily`].
    #[must_use]
    pub const fn registered_families() -> &'static [BackboneFamily] {
        &BackboneFamily::ALL
    }

    /// Resolves a HuggingFace `model_type` string into its [`BackboneFamily`] and
    /// [`BackboneCapabilities`].
    ///
    /// # Errors
    /// Propagates [`LmTrainError::Config`] for unregistered model types.
    pub fn resolve(model_type: &str) -> Result<(BackboneFamily, BackboneCapabilities)> {
        let fam = BackboneFamily::from_model_type(model_type)?;
        Ok((fam, fam.capabilities()))
    }
}
