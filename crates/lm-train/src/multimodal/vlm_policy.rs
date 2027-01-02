//! Strongly-typed Vision-Language Model (VLM) submodule training policies and vision tower
//! architecture configurations (`Qwen2.5-VL`, `Qwen3-VL`, `Gemma3/SigLIP2`, `Pixtral/LLaVA`).
#![forbid(unsafe_code)]

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use super::MultimodalWrapperConfig;
use crate::{
    error::{LmTrainError, Result},
    fp8_delayed::Fp8TrainConfig,
    recipe_v2::SubmodulePolicy,
};

/// Supported Vision-Language Model vision-tower architecture families.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionArchKind {
    /// Qwen2-VL / Qwen2.5-VL (`RMSNorm`, 2D Rotary, `SwiGLU`, `2x2` spatial merger).
    #[default]
    Qwen2_5Vl,
    /// Qwen3-VL (`LayerNorm`, 2D Rotary, `GELU`, `2x2` spatial merger).
    Qwen3Vl,
    /// Gemma 3 / PaliGemma / SigLIP2 (`LayerNorm`, learned/sinusoidal 2D pos, `GELU`).
    Gemma3Siglip,
    /// Pixtral / LLaVA (`RMSNorm`, 2D Rotary, `SwiGLU`, linear/MLP projector).
    PixtralLlava,
}

impl VisionArchKind {
    /// Canonical lowercase identifier for metadata and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen2_5Vl => "qwen2_5_vl",
            Self::Qwen3Vl => "qwen3_vl",
            Self::Gemma3Siglip => "gemma3_siglip",
            Self::PixtralLlava => "pixtral_llava",
        }
    }
}

impl fmt::Display for VisionArchKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VisionArchKind {
    type Err = LmTrainError;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "qwen2_5_vl" | "qwen2.5-vl" | "qwen2_vl" | "qwen2-vl" => Ok(Self::Qwen2_5Vl),
            "qwen3_vl" | "qwen3-vl" | "qwen3_vl_moe" => Ok(Self::Qwen3Vl),
            "gemma3" | "gemma3_siglip" | "paligemma" | "siglip" | "siglip2" => {
                Ok(Self::Gemma3Siglip)
            }
            "pixtral" | "pixtral_llava" | "llava" | "llava_next" | "mistral3" => {
                Ok(Self::PixtralLlava)
            }
            other => Err(LmTrainError::Config(format!(
                "unsupported VLM vision architecture `{other}` (expected `qwen2_5_vl`, \
                 `qwen3_vl`, `gemma3_siglip`, or `pixtral_llava`)"
            ))),
        }
    }
}

/// Normalization layer variant inside a ViT block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionNormKind {
    /// Standard LayerNorm (`weight`, optional `bias`).
    LayerNorm,
    /// Root Mean Square LayerNorm (`weight` only).
    #[default]
    RmsNorm,
}

/// Feed-forward MLP variant inside a ViT block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionMlpKind {
    /// 2-layer GELU MLP (`fc1 -> GELU -> fc2`).
    Gelu,
    /// Gated SwiGLU MLP (`SiLU(gate) * up -> down`).
    #[default]
    SwiGlu,
}

/// 2D positional encoding strategy inside [`VisionTowerEncoder`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionPosEmbKind {
    /// 2D axial rotary embeddings applied to Q and K (`axial_rope_2d`).
    #[default]
    Rotary2D,
    /// Parameter-free 2D sinusoidal positional embeddings added after patch projection.
    Sinusoidal2D,
    /// Trainable/frozen learned positional embedding table added after patch projection.
    Learned2D,
}

/// Patch embedding execution mode for 4D `[B, C, H, W]` image tensors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchEmbedMode {
    /// Strided `Conv2d(kernel=patch_size, stride=patch_size)` (falls back to unfolded linear when
    /// LoRA/QAT is active on the patch projection).
    #[default]
    Conv2d,
    /// Unfold `[B, C, H, W]` into `[B, N_patches, C * P * P]` and apply linear projection.
    Linear,
}

/// Strongly-typed training policy for the Vision Tower encoder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum VisionTrainPolicy {
    /// Keep all vision tower parameters frozen and run forward inside `no_grad` (zero activation
    /// graph VRAM overhead).
    #[default]
    Frozen,
    /// Freeze vision base weights and attach trainable LoRA adapters (`rank`, `alpha`).
    Lora {
        /// Low-rank adapter dimension `r >= 1`.
        rank: usize,
        /// Scaling alpha (`scale = alpha / r`).
        alpha: f32,
    },
    /// Train all vision tower parameters end-to-end.
    Full,
}

impl VisionTrainPolicy {
    /// Maps this vision policy to the underlying [`SubmodulePolicy`], optionally upgrading `Full`
    /// to `Qat` when Group-STE QAT is active.
    #[must_use]
    pub const fn to_submodule_policy(self, enable_qat: bool) -> SubmodulePolicy {
        match self {
            Self::Frozen => SubmodulePolicy::Freeze,
            Self::Lora { .. } => SubmodulePolicy::Lora,
            Self::Full => {
                if enable_qat {
                    SubmodulePolicy::Qat
                } else {
                    SubmodulePolicy::Full
                }
            }
        }
    }

    /// Canonical policy label (`"frozen"`, `"lora"`, `"full"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Frozen => "frozen",
            Self::Lora { .. } => "lora",
            Self::Full => "full",
        }
    }

    /// Parses a policy string (`frozen` / `freeze`, `lora`, `full`) with explicit LoRA defaults.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on unrecognized policy strings or invalid LoRA rank/alpha.
    pub fn parse_with_lora(raw: &str, rank: usize, alpha: Option<f32>) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "frozen" | "freeze" => Ok(Self::Frozen),
            "lora" => {
                if rank == 0 || rank > 512 {
                    return Err(LmTrainError::Config(format!(
                        "vision LoRA rank must be in 1..=512, got {rank}"
                    )));
                }
                let a = alpha.unwrap_or((rank * 2) as f32);
                if !a.is_finite() || a <= 0.0 {
                    return Err(LmTrainError::Config(format!(
                        "vision LoRA alpha must be positive finite, got {a}"
                    )));
                }
                Ok(Self::Lora { rank, alpha: a })
            }
            "full" => Ok(Self::Full),
            other => Err(LmTrainError::Config(format!(
                "invalid vision policy `{other}` (expected `frozen`, `lora`, or `full`)"
            ))),
        }
    }
}

impl fmt::Display for VisionTrainPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for VisionTrainPolicy {
    type Err = LmTrainError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_with_lora(s, 16, None)
    }
}

/// Strongly-typed training policy for the Vision-to-LLM multimodal projector / patch merger.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ProjectorTrainPolicy {
    /// Keep projector parameters frozen.
    Frozen,
    /// Train all projector parameters end-to-end (recommended default for multimodal alignment).
    #[default]
    Full,
    /// Freeze projector base weights and attach trainable LoRA adapters (`rank`, `alpha`).
    Lora {
        /// Low-rank adapter dimension `r >= 1`.
        rank: usize,
        /// Scaling alpha (`scale = alpha / r`).
        alpha: f32,
    },
}

impl ProjectorTrainPolicy {
    /// Maps this projector policy to [`SubmodulePolicy`].
    #[must_use]
    pub const fn to_submodule_policy(self, enable_qat: bool) -> SubmodulePolicy {
        match self {
            Self::Frozen => SubmodulePolicy::Freeze,
            Self::Full => {
                if enable_qat {
                    SubmodulePolicy::Qat
                } else {
                    SubmodulePolicy::Full
                }
            }
            Self::Lora { .. } => SubmodulePolicy::Lora,
        }
    }

    /// Canonical policy label (`"frozen"`, `"full"`, `"lora"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Frozen => "frozen",
            Self::Full => "full",
            Self::Lora { .. } => "lora",
        }
    }

    /// Parses a projector policy string (`frozen` / `freeze`, `full`, `lora`).
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid policy strings or LoRA hyperparameters.
    pub fn parse_with_lora(raw: &str, rank: usize, alpha: Option<f32>) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "frozen" | "freeze" => Ok(Self::Frozen),
            "full" => Ok(Self::Full),
            "lora" => {
                if rank == 0 || rank > 512 {
                    return Err(LmTrainError::Config(format!(
                        "projector LoRA rank must be in 1..=512, got {rank}"
                    )));
                }
                let a = alpha.unwrap_or((rank * 2) as f32);
                if !a.is_finite() || a <= 0.0 {
                    return Err(LmTrainError::Config(format!(
                        "projector LoRA alpha must be positive finite, got {a}"
                    )));
                }
                Ok(Self::Lora { rank, alpha: a })
            }
            other => Err(LmTrainError::Config(format!(
                "invalid projector policy `{other}` (expected `frozen`, `full`, or `lora`)"
            ))),
        }
    }
}

impl fmt::Display for ProjectorTrainPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for ProjectorTrainPolicy {
    type Err = LmTrainError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_with_lora(s, 16, None)
    }
}

/// Strongly-typed training policy for the Causal LM backbone in VLM SFT.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum LlmTrainPolicy {
    /// Frozen BF16/FP32 base weights with trainable LoRA adapters.
    Lora {
        /// LoRA rank `r >= 1`.
        rank: usize,
        /// LoRA alpha (`scale = alpha / r`).
        alpha: f32,
    },
    /// Group-quantized (`Q4` or `Q8`) frozen base weights with trainable LoRA adapters.
    QLora {
        /// LoRA rank `r >= 1`.
        rank: usize,
        /// LoRA alpha (`scale = alpha / r`).
        alpha: f32,
        /// Quantization bit-width (`4` or `8`).
        bits: u32,
        /// Quantization group size (`32`, `64`, or `128`).
        group_size: u32,
    },
    /// Full-parameter Causal LM fine-tuning (optionally with Group-STE QAT).
    Full,
    /// Delayed-Scaling FP8 (`E4M3` forward x `E5M2 x E4M3` backward) over decoder projections
    /// with strict `first_last_bf16` guard on `embed_tokens` and `lm_head`.
    Fp8Delayed {
        /// Delayed-scaling FP8 configuration.
        config: Fp8TrainConfig,
    },
}

impl Default for LlmTrainPolicy {
    fn default() -> Self {
        Self::Lora {
            rank: 16,
            alpha: 32.0,
        }
    }
}

impl LlmTrainPolicy {
    /// Canonical policy label (`"lora"`, `"qlora"`, `"full"`, `"fp8_delayed"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Lora { .. } => "lora",
            Self::QLora { .. } => "qlora",
            Self::Full => "full",
            Self::Fp8Delayed { .. } => "fp8_delayed",
        }
    }

    /// Maps this LLM policy to [`SubmodulePolicy`].
    #[must_use]
    pub const fn to_submodule_policy(self, enable_qat: bool) -> SubmodulePolicy {
        match self {
            Self::Lora { .. } | Self::QLora { .. } => SubmodulePolicy::Lora,
            Self::Full => {
                if enable_qat {
                    SubmodulePolicy::Qat
                } else {
                    SubmodulePolicy::Full
                }
            }
            Self::Fp8Delayed { .. } => SubmodulePolicy::Full,
        }
    }

    /// Parses an LLM policy string (`lora`, `qlora`, `full`, `fp8` / `fp8_delayed`).
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid policy or hyperparameters.
    pub fn parse_with_options(
        raw: &str,
        rank: usize,
        alpha: Option<f32>,
        qlora_bits: u32,
        group_size: u32,
    ) -> Result<Self> {
        let r = rank.max(1);
        let a = alpha.unwrap_or((r * 2) as f32);
        match raw.trim().to_ascii_lowercase().as_str() {
            "lora" => {
                if rank == 0 || rank > 512 || !a.is_finite() || a <= 0.0 {
                    return Err(LmTrainError::Config(format!(
                        "invalid LLM LoRA params: rank={rank}, alpha={a}"
                    )));
                }
                Ok(Self::Lora { rank, alpha: a })
            }
            "qlora" | "q4" | "q8" => {
                let bits = match raw.trim().to_ascii_lowercase().as_str() {
                    "q4" => 4,
                    "q8" => 8,
                    _ => qlora_bits,
                };
                if !matches!(bits, 4 | 8) || !matches!(group_size, 32 | 64 | 128) {
                    return Err(LmTrainError::Config(format!(
                        "invalid QLoRA quant params: bits={bits}, group_size={group_size}"
                    )));
                }
                if rank == 0 || rank > 512 || !a.is_finite() || a <= 0.0 {
                    return Err(LmTrainError::Config(format!(
                        "invalid QLoRA adapter params: rank={rank}, alpha={a}"
                    )));
                }
                Ok(Self::QLora {
                    rank,
                    alpha: a,
                    bits,
                    group_size,
                })
            }
            "full" => Ok(Self::Full),
            "fp8" | "fp8_delayed" | "fp8-delayed" => {
                let cfg = Fp8TrainConfig::enabled_default();
                cfg.validate()?;
                Ok(Self::Fp8Delayed { config: cfg })
            }
            other => Err(LmTrainError::Config(format!(
                "invalid LLM policy `{other}` (expected `lora`, `qlora`, `full`, or `fp8_delayed`)"
            ))),
        }
    }
}

impl fmt::Display for LlmTrainPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Unified per-submodule VLM policy, learning-rate multiplier, and optional Group-STE QAT config.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct VlmSubmoduleConfig {
    /// Vision encoder policy (`Frozen`, `Lora`, `Full`).
    pub vision_policy: VisionTrainPolicy,
    /// Cross-modal projector policy (`Frozen`, `Full`, `Lora`).
    pub projector_policy: ProjectorTrainPolicy,
    /// Causal LM backbone policy (`Lora`, `QLora`, `Full`, `Fp8Delayed`).
    pub llm_policy: LlmTrainPolicy,
    /// Relative learning rate multiplier for vision encoder parameters (default `0.1`).
    pub vision_lr_scale: f32,
    /// Relative learning rate multiplier for projector parameters (default `2.0`).
    pub projector_lr_scale: f32,
    /// Relative learning rate multiplier for LLM parameters (default `1.0`).
    pub llm_lr_scale: f32,
    /// Optional Group-STE QAT bit-width (`4` or `8`) applied to `Full` submodules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qat_bits: Option<u32>,
    /// QAT group size (`32`, `64`, or `128`).
    pub qat_group_size: u32,
    /// Global optimizer step at which delayed Group-STE QAT activates (`0` = immediate).
    pub qat_start_step: u64,
}

impl Default for VlmSubmoduleConfig {
    fn default() -> Self {
        Self {
            vision_policy: VisionTrainPolicy::Frozen,
            projector_policy: ProjectorTrainPolicy::Full,
            llm_policy: LlmTrainPolicy::default(),
            vision_lr_scale: 0.1,
            projector_lr_scale: 2.0,
            llm_lr_scale: 1.0,
            qat_bits: None,
            qat_group_size: 64,
            qat_start_step: 0,
        }
    }
}

impl VlmSubmoduleConfig {
    /// Validates all per-submodule policies, LR scales, and optional QAT settings.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if any LR scale, QAT setting, or LoRA rank is invalid.
    pub fn validate(&self) -> Result<()> {
        for (name, scale) in [
            ("vision_lr_scale", self.vision_lr_scale),
            ("projector_lr_scale", self.projector_lr_scale),
            ("llm_lr_scale", self.llm_lr_scale),
        ] {
            if !scale.is_finite() || scale < 0.0 || scale > 100.0 {
                return Err(LmTrainError::Config(format!(
                    "{name} must be finite in [0, 100], got {scale}"
                )));
            }
        }
        if let Some(bits) = self.qat_bits {
            if !matches!(bits, 4 | 8) {
                return Err(LmTrainError::Config(format!(
                    "qat_bits must be 4 or 8, got {bits}"
                )));
            }
            if !matches!(self.qat_group_size, 32 | 64 | 128) {
                return Err(LmTrainError::Config(format!(
                    "qat_group_size must be 32, 64, or 128, got {}",
                    self.qat_group_size
                )));
            }
        }
        if let VisionTrainPolicy::Lora { rank, alpha } = self.vision_policy
            && (rank == 0 || !alpha.is_finite() || alpha <= 0.0)
        {
            return Err(LmTrainError::Config(
                "vision LoRA requires rank >= 1 and positive finite alpha".to_owned(),
            ));
        }
        if let ProjectorTrainPolicy::Lora { rank, alpha } = self.projector_policy
            && (rank == 0 || !alpha.is_finite() || alpha <= 0.0)
        {
            return Err(LmTrainError::Config(
                "projector LoRA requires rank >= 1 and positive finite alpha".to_owned(),
            ));
        }
        match self.llm_policy {
            LlmTrainPolicy::Lora { rank, alpha } => {
                if rank == 0 || !alpha.is_finite() || alpha <= 0.0 {
                    return Err(LmTrainError::Config(
                        "LLM LoRA requires rank >= 1 and positive finite alpha".to_owned(),
                    ));
                }
            }
            LlmTrainPolicy::QLora {
                rank,
                alpha,
                bits,
                group_size,
            } => {
                if rank == 0
                    || !alpha.is_finite()
                    || alpha <= 0.0
                    || !matches!(bits, 4 | 8)
                    || !matches!(group_size, 32 | 64 | 128)
                {
                    return Err(LmTrainError::Config(
                        "invalid LLM QLoRA configuration".to_owned(),
                    ));
                }
            }
            LlmTrainPolicy::Fp8Delayed { config } => {
                config.validate()?;
                if self.qat_bits.is_some() {
                    return Err(LmTrainError::Config(
                        "Fp8Delayed cannot be combined with Group-STE QAT".to_owned(),
                    ));
                }
            }
            LlmTrainPolicy::Full => {}
        }
        Ok(())
    }

    /// Converts this VLM submodule policy into a generic [`MultimodalWrapperConfig`] for
    /// [`super::MultimodalWrapper`].
    #[must_use]
    pub fn to_wrapper_config(&self) -> MultimodalWrapperConfig {
        let enable_qat = self.qat_bits.is_some();
        let (rank, alpha) = match (self.vision_policy, self.projector_policy, self.llm_policy) {
            (VisionTrainPolicy::Lora { rank, alpha }, _, _)
            | (_, ProjectorTrainPolicy::Lora { rank, alpha }, _)
            | (_, _, LlmTrainPolicy::Lora { rank, alpha })
            | (_, _, LlmTrainPolicy::QLora { rank, alpha, .. }) => (rank, alpha),
            _ => (16, 32.0),
        };
        MultimodalWrapperConfig {
            encoder_policy: self.vision_policy.to_submodule_policy(enable_qat),
            projector_policy: self.projector_policy.to_submodule_policy(enable_qat),
            llm_policy: self.llm_policy.to_submodule_policy(enable_qat),
            encoder_lr_scale: self.vision_lr_scale,
            projector_lr_scale: self.projector_lr_scale,
            llm_lr_scale: self.llm_lr_scale,
            adapter_rank: rank,
            adapter_alpha: alpha,
            qat_bits: self.qat_bits.unwrap_or(0),
            encoder_qat_bits: self.qat_bits,
            embed_qat_bits: self.qat_bits,
            llm_qat_bits: self.qat_bits,
            qat_group_size: self.qat_group_size,
            qat_start_step: self.qat_start_step,
        }
    }
}

/// Architecture hyperparameters for [`VisionTowerEncoder`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VisionTowerConfig {
    /// Vision tower architecture family (`Qwen2_5Vl`, `Qwen3Vl`, `Gemma3Siglip`, `PixtralLlava`).
    pub arch: VisionArchKind,
    /// Input image channels (typically `3` for RGB).
    pub in_channels: usize,
    /// Square spatial patch size `P` (e.g., `14` or `16`).
    pub patch_size: usize,
    /// ViT hidden width `D_v`.
    pub hidden_size: usize,
    /// ViT MLP intermediate dimension.
    pub intermediate_size: usize,
    /// Number of ViT self-attention heads (`hidden_size % num_heads == 0`).
    pub num_heads: usize,
    /// Number of ViT encoder layers.
    pub num_layers: usize,
    /// Spatial merge factor `m` (`2` merges `2x2 = 4` adjacent patches into one merged token;
    /// `1` disables spatial merging).
    pub spatial_merge_size: usize,
    /// Normalization layer kind (`RmsNorm` or `LayerNorm`).
    pub norm_kind: VisionNormKind,
    /// Feed-forward MLP kind (`SwiGlu` or `Gelu`).
    pub mlp_kind: VisionMlpKind,
    /// 2D positional embedding strategy (`Rotary2D`, `Sinusoidal2D`, `Learned2D`).
    pub pos_emb_kind: VisionPosEmbKind,
    /// Base frequency for 2D rotary embeddings (default `10_000.0`).
    pub rope_theta: f32,
    /// Normalization epsilon (default `1e-6`).
    pub norm_eps: f32,
    /// Whether attention / MLP linear projections include bias vectors.
    pub use_bias: bool,
    /// Patch embedding execution mode (`Conv2d` vs `Linear`).
    pub patch_embed_mode: PatchEmbedMode,
    /// Maximum patch table size when using `VisionPosEmbKind::Learned2D`.
    pub max_patches: usize,
}

impl VisionTowerConfig {
    /// Compact deterministic preset matching the `Qwen2.5-VL` vision tower topology.
    #[must_use]
    pub fn qwen2_5_vl_nano() -> Self {
        Self {
            arch: VisionArchKind::Qwen2_5Vl,
            in_channels: 3,
            patch_size: 4,
            hidden_size: 32,
            intermediate_size: 64,
            num_heads: 4,
            num_layers: 2,
            spatial_merge_size: 2,
            norm_kind: VisionNormKind::RmsNorm,
            mlp_kind: VisionMlpKind::SwiGlu,
            pos_emb_kind: VisionPosEmbKind::Rotary2D,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
            use_bias: true,
            patch_embed_mode: PatchEmbedMode::Conv2d,
            max_patches: 1024,
        }
    }

    /// Compact deterministic preset matching the `Qwen3-VL` vision tower topology.
    #[must_use]
    pub fn qwen3_vl_nano() -> Self {
        Self {
            arch: VisionArchKind::Qwen3Vl,
            norm_kind: VisionNormKind::LayerNorm,
            mlp_kind: VisionMlpKind::Gelu,
            ..Self::qwen2_5_vl_nano()
        }
    }

    /// Compact deterministic preset matching the `Gemma3 / SigLIP2` vision tower topology.
    #[must_use]
    pub fn gemma3_siglip_nano() -> Self {
        Self {
            arch: VisionArchKind::Gemma3Siglip,
            spatial_merge_size: 2,
            norm_kind: VisionNormKind::LayerNorm,
            mlp_kind: VisionMlpKind::Gelu,
            pos_emb_kind: VisionPosEmbKind::Learned2D,
            use_bias: true,
            ..Self::qwen2_5_vl_nano()
        }
    }

    /// Compact deterministic preset matching the `Pixtral / LLaVA` vision tower topology.
    #[must_use]
    pub fn pixtral_nano() -> Self {
        Self {
            arch: VisionArchKind::PixtralLlava,
            spatial_merge_size: 1,
            norm_kind: VisionNormKind::RmsNorm,
            mlp_kind: VisionMlpKind::SwiGlu,
            pos_emb_kind: VisionPosEmbKind::Rotary2D,
            use_bias: false,
            ..Self::qwen2_5_vl_nano()
        }
    }

    /// Parses a [`VisionTowerConfig`] from a HuggingFace VLM `config.json` JSON value
    /// (`vision_config` sub-object for Qwen2.5-VL / Qwen3-VL / Gemma3 / Pixtral / LLaVA).
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if required dimensions are missing or invalid.
    pub fn from_hf_config_value(root: &serde_json::Value) -> Result<Self> {
        let model_type = root
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("qwen2_5_vl")
            .to_ascii_lowercase();
        let vc = root.get("vision_config").unwrap_or(root);

        let arch = if model_type.contains("qwen3") {
            VisionArchKind::Qwen3Vl
        } else if model_type.contains("gemma")
            || model_type.contains("paligemma")
            || model_type.contains("siglip")
        {
            VisionArchKind::Gemma3Siglip
        } else if model_type.contains("pixtral")
            || model_type.contains("llava")
            || model_type.contains("mistral")
        {
            VisionArchKind::PixtralLlava
        } else {
            VisionArchKind::Qwen2_5Vl
        };

        let get_usize = |keys: &[&str], default: usize| -> usize {
            keys.iter()
                .find_map(|k| vc.get(*k).and_then(serde_json::Value::as_u64))
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(default)
        };

        let hidden_size = get_usize(&["hidden_size", "embed_dim"], 1280);
        let num_heads = get_usize(&["num_heads", "num_attention_heads"], 16);
        let intermediate_size = get_usize(&["intermediate_size", "mlp_dim"], hidden_size * 4);
        let num_layers = get_usize(&["depth", "num_hidden_layers", "num_layers"], 24);
        let patch_size = get_usize(&["patch_size"], 14);
        let in_channels = get_usize(&["in_channels", "in_chans", "num_channels"], 3);
        let spatial_merge_size = get_usize(
            &["spatial_merge_size", "spatial_patch_size"],
            match arch {
                VisionArchKind::Qwen2_5Vl | VisionArchKind::Qwen3Vl => 2,
                VisionArchKind::Gemma3Siglip | VisionArchKind::PixtralLlava => 1,
            },
        );
        let (norm_kind, mlp_kind, pos_emb_kind, use_bias) = match arch {
            VisionArchKind::Qwen2_5Vl => (
                VisionNormKind::RmsNorm,
                VisionMlpKind::SwiGlu,
                VisionPosEmbKind::Rotary2D,
                true,
            ),
            VisionArchKind::Qwen3Vl => (
                VisionNormKind::LayerNorm,
                VisionMlpKind::Gelu,
                VisionPosEmbKind::Rotary2D,
                true,
            ),
            VisionArchKind::Gemma3Siglip => (
                VisionNormKind::LayerNorm,
                VisionMlpKind::Gelu,
                VisionPosEmbKind::Learned2D,
                true,
            ),
            VisionArchKind::PixtralLlava => (
                VisionNormKind::RmsNorm,
                VisionMlpKind::SwiGlu,
                VisionPosEmbKind::Rotary2D,
                false,
            ),
        };
        let rope_theta = vc
            .get("rope_theta")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(10_000.0) as f32;
        let norm_eps = vc
            .get("layer_norm_eps")
            .or_else(|| vc.get("rms_norm_eps"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1e-6) as f32;

        let cfg = Self {
            arch,
            in_channels,
            patch_size,
            hidden_size,
            intermediate_size,
            num_heads,
            num_layers,
            spatial_merge_size,
            norm_kind,
            mlp_kind,
            pos_emb_kind,
            rope_theta,
            norm_eps,
            use_bias,
            patch_embed_mode: PatchEmbedMode::Conv2d,
            max_patches: get_usize(&["num_position_embeddings", "max_patches"], 4096),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Raw flattened patch vector dimension (`in_channels * patch_size * patch_size`).
    #[must_use]
    pub const fn patch_dim(&self) -> usize {
        self.in_channels * self.patch_size * self.patch_size
    }

    /// Output feature dimension after `spatial_merge_size x spatial_merge_size` spatial merging
    /// (`hidden_size * m * m`), which matches the input dimension of
    /// [`super::MultimodalProjector`].
    #[must_use]
    pub const fn merged_output_dim(&self) -> usize {
        let m = if self.spatial_merge_size == 0 {
            1
        } else {
            self.spatial_merge_size
        };
        self.hidden_size * m * m
    }

    /// Validates all vision tower hyperparameters.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on zero or indivisible dimensions.
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0
            || self.patch_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_heads == 0
            || self.num_layers == 0
            || self.spatial_merge_size == 0
        {
            return Err(LmTrainError::Config(format!(
                "VisionTowerConfig dimensions must be > 0: {self:?}"
            )));
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(LmTrainError::Config(format!(
                "VisionTowerConfig hidden_size ({}) must be divisible by num_heads ({})",
                self.hidden_size, self.num_heads
            )));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "VisionTowerConfig norm_eps must be positive finite, got {}",
                self.norm_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "VisionTowerConfig rope_theta must be positive finite, got {}",
                self.rope_theta
            )));
        }
        Ok(())
    }
}
