//! Declarative configuration types for shared Vision Transformers (`SigLIP2`, `Qwen-NaViT`,
//! `Pixtral-ViT`) and their multimodal projectors, parsed from Hugging Face `config.json`.
#![forbid(unsafe_code)]

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{ModelKitError, Result};

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// Supported Vision Transformer tower architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum VisionArchitecture {
    /// SigLIP / SigLIP2 (`siglip_vision_model`, PaliGemma, Gemma 3/4, InternVL): Conv2d patch
    /// embed + learned 2D pos embed (with bilinear interpolation) + LayerNorm + bidirectional
    /// MHSA + GELU MLP + `post_layernorm`.
    Siglip2,
    /// Qwen2.5-VL / Qwen3-VL / DeepSeek-OCR NaViT: Conv2d/Conv3d patch embed + dynamic
    /// resolution `grid_thw` + 2D RoPE + varlen `cu_seqlens` bidirectional attention +
    /// RMSNorm/LayerNorm + SwiGLU/GELU MLP + `spatial_merge_size` patch merger.
    QwenNaViT,
    /// Pixtral / Mistral-Vision ViT: Conv2d patch embed + 2D Pixtral RoPE + Pre-RMSNorm +
    /// SwiGLU MLP + block-diagonal multi-image bidirectional attention.
    PixtralVit,
}

/// Normalization primitive used in vision transformer blocks and projectors.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionNormKind {
    /// Standard affine LayerNorm (`(x - mean) / sqrt(var + eps) * weight + bias`).
    LayerNorm {
        /// Numerical stability epsilon (`> 0`).
        eps: f32,
    },
    /// RMSNorm (`x / sqrt(mean(x^2) + eps) * weight`).
    RmsNorm {
        /// Numerical stability epsilon (`> 0`).
        eps: f32,
    },
}

impl VisionNormKind {
    /// Returns `true` for RMSNorm, `false` for LayerNorm.
    #[must_use]
    pub const fn is_rmsnorm(self) -> bool {
        matches!(self, Self::RmsNorm { .. })
    }

    /// Numerical stability epsilon.
    #[must_use]
    pub const fn eps(self) -> f32 {
        match self {
            Self::LayerNorm { eps } | Self::RmsNorm { eps } => eps,
        }
    }
}

/// Feed-forward MLP family inside a vision transformer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionMlpKind {
    /// Two-projection GELU (tanh-approx) MLP (`fc1` -> GELU -> `fc2`).
    Gelu,
    /// Gated SwiGLU MLP (`silu(gate_proj(x)) * up_proj(x)` -> `down_proj`).
    SwiGlu,
}

/// Elementwise activation inside a 2-layer [`VisionProjectorKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionProjectorActivation {
    /// Tanh-approximate GELU.
    Gelu,
    /// SiLU / Swish.
    Silu,
}

/// Multimodal projector architecture mapping vision hidden states into the LLM hidden dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionProjectorKind {
    /// Single linear projection `[out_dim, in_dim]`.
    Linear,
    /// Two-layer MLP (`fc1 -> act -> fc2`).
    Mlp2Layer {
        /// Hidden activation (`Gelu` or `Silu`).
        activation: VisionProjectorActivation,
    },
    /// Qwen2.5-VL / Qwen3-VL `spatial_merge_size × spatial_merge_size` patch merger + 2-layer MLP
    /// (optional pre-norm -> reshape `[N / m^2, H * m^2]` -> `fc1 -> act -> fc2`).
    SpatialMergeMlp {
        /// Spatial merge factor along both H and W (e.g. `2` merges `2×2 = 4` patches per token).
        spatial_merge_size: usize,
        /// Hidden activation (`Gelu` or `Silu`).
        activation: VisionProjectorActivation,
    },
}

/// Complete declarative configuration for a shared [`super::VisionTower`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionTowerConfig {
    /// Vision tower family (`Siglip2`, `QwenNaViT`, `PixtralVit`).
    pub architecture: VisionArchitecture,
    /// Vision hidden width `H`.
    pub hidden_size: usize,
    /// Feed-forward intermediate width `I`.
    pub intermediate_size: usize,
    /// Number of transformer encoder blocks.
    pub num_hidden_layers: usize,
    /// Number of bidirectional self-attention heads.
    pub num_attention_heads: usize,
    /// Per-head dimension (`hidden_size / num_attention_heads`).
    pub head_dim: usize,
    /// Spatial patch size `P` (square `P × P` patches).
    pub patch_size: usize,
    /// Temporal patch stride (`1` for 2D Conv2d towers; `2` for Qwen-NaViT Conv3d).
    pub temporal_patch_size: usize,
    /// Number of input image channels (typically `3` for RGB).
    pub num_channels: usize,
    /// Nominal image edge length (`image_size` for fixed/max-edge towers).
    pub image_size: usize,
    /// Spatial merge factor (`1` for SigLIP2/Pixtral, `2` for Qwen-NaViT).
    pub spatial_merge_size: usize,
    /// Normalization layer specification.
    pub norm: VisionNormKind,
    /// Block MLP specification.
    pub mlp: VisionMlpKind,
    /// Whether Q/K/V projections have bias vectors.
    pub qkv_bias: bool,
    /// Whether attention output projection has a bias vector.
    pub proj_bias: bool,
    /// Whether patch embedding has a bias vector.
    pub patch_embed_bias: bool,
    /// 2D rotary base frequency (`None` for SigLIP2, `Some(theta)` for QwenNaViT / PixtralVit).
    pub rope_theta: Option<f32>,
    /// Learned 2D positional embedding table entry count (must be a perfect square `S × S`), if
    /// present.
    pub num_position_embeddings: Option<usize>,
    /// Whether the tower ends with a final normalization layer (`post_layernorm` in SigLIP2).
    pub use_post_norm: bool,
    /// Optional target LLM hidden dimension for a companion [`super::VisionProjector`].
    pub out_hidden_size: Option<usize>,
    /// Optional companion projector architecture inferred from config.
    pub projector_kind: Option<VisionProjectorKind>,
    /// Per-channel RGB normalization mean (after `/ 255.0`).
    pub image_mean: [f32; 3],
    /// Per-channel RGB normalization standard deviation (after `/ 255.0`).
    pub image_std: [f32; 3],
    /// Minimum pixel budget for dynamic smart-resize (`QwenNaViT`).
    pub min_pixels: usize,
    /// Maximum pixel budget for dynamic smart-resize (`QwenNaViT`).
    pub max_pixels: usize,
}

impl VisionTowerConfig {
    /// Flattened input patch dimension `num_channels * temporal_patch_size * patch_size^2`.
    #[must_use]
    pub const fn patch_dim(&self) -> usize {
        self.num_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Reads and parses `config.json` from a checkpoint directory.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] if `config.json` cannot be read, exceeds size limits, or fails
    /// parsing/validation.
    #[allow(clippy::disallowed_methods)]
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let meta = std::fs::metadata(&path).map_err(|e| {
            ModelKitError::InvalidConfig(format!("failed to stat {}: {e}", path.display()))
        })?;
        if meta.len() > MAX_CONFIG_BYTES {
            return Err(ModelKitError::InvalidConfig(format!(
                "config.json exceeds maximum size ({} > {MAX_CONFIG_BYTES} bytes)",
                meta.len()
            )));
        }
        let raw = std::fs::read_to_string(&path).map_err(|e| {
            ModelKitError::InvalidConfig(format!("failed to read {}: {e}", path.display()))
        })?;
        Self::from_hf_config_json(&raw)
    }

    /// Parses a Hugging Face `config.json` string (either a standalone vision config or a
    /// multimodal VLM config containing a nested `"vision_config"` object).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on malformed JSON, unsupported architecture, or
    /// invalid dimensions.
    pub fn from_hf_config_json(json: &str) -> Result<Self> {
        if json.len() as u64 > MAX_CONFIG_BYTES {
            return Err(ModelKitError::InvalidConfig(format!(
                "vision config JSON exceeds {MAX_CONFIG_BYTES} bytes"
            )));
        }
        let root: Value = serde_json::from_str(json).map_err(|e| {
            ModelKitError::InvalidConfig(format!("invalid vision config JSON: {e}"))
        })?;
        let root_obj = root.as_object().ok_or_else(|| {
            ModelKitError::InvalidConfig("config root must be a JSON object".into())
        })?;

        let outer_model_type = root_obj
            .get("model_type")
            .and_then(Value::as_str)
            .map(str::to_ascii_lowercase);
        let v_val = root_obj.get("vision_config").unwrap_or(&root);
        let v = v_val.as_object().ok_or_else(|| {
            ModelKitError::InvalidConfig("vision_config must be a JSON object".into())
        })?;

        let inner_model_type = v
            .get("model_type")
            .and_then(Value::as_str)
            .map(str::to_ascii_lowercase);

        let arch =
            detect_architecture(inner_model_type.as_deref(), outer_model_type.as_deref(), v)?;

        let out_hidden_from_root = root_obj
            .get("text_config")
            .and_then(Value::as_object)
            .and_then(|t| get_usize(t, &["hidden_size"]))
            .or_else(|| {
                if root_obj.contains_key("vision_config") {
                    get_usize(root_obj, &["hidden_size"])
                } else {
                    None
                }
            });

        let cfg = match arch {
            VisionArchitecture::Siglip2 => parse_siglip2(v, out_hidden_from_root)?,
            VisionArchitecture::QwenNaViT => {
                let is_qwen3 = inner_model_type
                    .as_deref()
                    .is_some_and(|s| s.contains("qwen3"))
                    || outer_model_type
                        .as_deref()
                        .is_some_and(|s| s.contains("qwen3"));
                parse_qwen_navit(v, out_hidden_from_root, is_qwen3)?
            }
            VisionArchitecture::PixtralVit => parse_pixtral(v, out_hidden_from_root)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all numeric and structural invariants of this vision tower config.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on any invalid dimension or hyperparameter.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.patch_size == 0
            || self.temporal_patch_size == 0
            || self.num_channels == 0
            || self.spatial_merge_size == 0
        {
            return Err(ModelKitError::InvalidConfig(
                "vision dimensions (hidden_size, intermediate_size, num_hidden_layers, \
                 num_attention_heads, patch_size, temporal_patch_size, num_channels, \
                 spatial_merge_size) must all be non-zero"
                    .to_owned(),
            ));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(ModelKitError::InvalidConfig(format!(
                "hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if self.head_dim != self.hidden_size / self.num_attention_heads {
            return Err(ModelKitError::InvalidConfig(format!(
                "head_dim ({}) != hidden_size / num_attention_heads ({})",
                self.head_dim,
                self.hidden_size / self.num_attention_heads
            )));
        }
        if !self.head_dim.is_multiple_of(4) || self.head_dim > 128 {
            return Err(ModelKitError::InvalidConfig(format!(
                "vision head_dim ({}) must be a multiple of 4 and <= 128",
                self.head_dim
            )));
        }
        let eps = self.norm.eps();
        if !eps.is_finite() || eps <= 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "vision norm eps must be finite and > 0, got {eps}"
            )));
        }
        if let Some(theta) = self.rope_theta
            && (!theta.is_finite() || theta <= 0.0)
        {
            return Err(ModelKitError::InvalidConfig(format!(
                "vision rope_theta must be finite and > 0, got {theta}"
            )));
        }
        if let Some(num_pos) = self.num_position_embeddings {
            let side = integer_sqrt(num_pos).ok_or_else(|| {
                ModelKitError::InvalidConfig(format!(
                    "num_position_embeddings ({num_pos}) must be a non-zero perfect square"
                ))
            })?;
            if side == 0 {
                return Err(ModelKitError::InvalidConfig(
                    "num_position_embeddings must be non-zero".to_owned(),
                ));
            }
        }
        for &s in &self.image_std {
            if !s.is_finite() || s <= 0.0 {
                return Err(ModelKitError::InvalidConfig(format!(
                    "image_std entries must be finite and > 0, got {:?}",
                    self.image_std
                )));
            }
        }
        Ok(())
    }
}

fn detect_architecture(
    inner: Option<&str>,
    outer: Option<&str>,
    v: &serde_json::Map<String, Value>,
) -> Result<VisionArchitecture> {
    for candidate in [inner, outer].into_iter().flatten() {
        match candidate {
            "siglip_vision_model"
            | "siglip2_vision_model"
            | "siglip"
            | "siglip2"
            | "paligemma"
            | "gemma3"
            | "gemma4"
            | "internvl_chat"
            | "intern_vit_6b" => return Ok(VisionArchitecture::Siglip2),
            "qwen2_5_vl" | "qwen2_5_vl_vision" | "qwen3_vl" | "qwen3_vl_vision"
            | "qwen3_vl_moe" | "qwen2_vl" | "qwen2_vl_vision" | "deepseek_ocr" => {
                return Ok(VisionArchitecture::QwenNaViT);
            }
            "pixtral" | "pixtral_vision" | "mistral3" => {
                return Ok(VisionArchitecture::PixtralVit);
            }
            _ => {}
        }
    }
    // Heuristic fallback when model_type is omitted in standalone vision_config blocks.
    if v.contains_key("spatial_merge_size") || v.contains_key("temporal_patch_size") {
        return Ok(VisionArchitecture::QwenNaViT);
    }
    if v.contains_key("rope_theta") && v.contains_key("rms_norm_eps") {
        return Ok(VisionArchitecture::PixtralVit);
    }
    Err(ModelKitError::InvalidConfig(format!(
        "unsupported vision model_type (inner={inner:?}, outer={outer:?}; supported: \
         siglip_vision_model, qwen2_5_vl, qwen3_vl, pixtral)"
    )))
}

fn parse_siglip2(
    v: &serde_json::Map<String, Value>,
    out_hidden_from_root: Option<usize>,
) -> Result<VisionTowerConfig> {
    let hidden_size = get_usize(v, &["hidden_size"]).unwrap_or(1152);
    let intermediate_size = get_usize(v, &["intermediate_size"]).unwrap_or(hidden_size * 4);
    let num_hidden_layers = get_usize(v, &["num_hidden_layers", "depth"]).unwrap_or(27);
    let num_attention_heads = get_usize(v, &["num_attention_heads", "num_heads"]).unwrap_or(16);
    let head_dim = get_usize(v, &["head_dim"])
        .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));
    let patch_size = get_usize(v, &["patch_size"]).unwrap_or(14);
    let image_size = get_usize(v, &["image_size"]).unwrap_or(384);
    let num_channels = get_usize(v, &["num_channels", "in_channels", "in_chans"]).unwrap_or(3);
    let eps = get_f32(v, &["layer_norm_eps", "norm_eps"]).unwrap_or(1e-6);

    let default_num_pos = if patch_size > 0 && image_size >= patch_size {
        let side = image_size / patch_size;
        Some(side * side)
    } else {
        None
    };
    let num_position_embeddings =
        get_usize(v, &["num_position_embeddings", "num_patches"]).or(default_num_pos);
    let out_hidden_size =
        get_usize(v, &["out_hidden_size", "projection_dim"]).or(out_hidden_from_root);
    let projector_kind = out_hidden_size.map(|_| VisionProjectorKind::Mlp2Layer {
        activation: VisionProjectorActivation::Gelu,
    });

    Ok(VisionTowerConfig {
        architecture: VisionArchitecture::Siglip2,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        head_dim,
        patch_size,
        temporal_patch_size: 1,
        num_channels,
        image_size,
        spatial_merge_size: 1,
        norm: VisionNormKind::LayerNorm { eps },
        mlp: VisionMlpKind::Gelu,
        qkv_bias: get_bool(v, &["qkv_bias", "attention_bias"]).unwrap_or(true),
        proj_bias: get_bool(v, &["proj_bias", "attention_bias"]).unwrap_or(true),
        patch_embed_bias: get_bool(v, &["patch_embed_bias"]).unwrap_or(true),
        rope_theta: None,
        num_position_embeddings,
        use_post_norm: get_bool(v, &["use_post_layernorm", "use_post_norm"]).unwrap_or(true),
        out_hidden_size,
        projector_kind,
        image_mean: get_f32_3(v, "image_mean").unwrap_or([0.5, 0.5, 0.5]),
        image_std: get_f32_3(v, "image_std").unwrap_or([0.5, 0.5, 0.5]),
        min_pixels: image_size.saturating_mul(image_size),
        max_pixels: image_size.saturating_mul(image_size),
    })
}

fn parse_qwen_navit(
    v: &serde_json::Map<String, Value>,
    out_hidden_from_root: Option<usize>,
    is_qwen3: bool,
) -> Result<VisionTowerConfig> {
    let hidden_size = get_usize(v, &["hidden_size", "embed_dim"]).unwrap_or(1280);
    let intermediate_size = get_usize(v, &["intermediate_size"]).unwrap_or(hidden_size * 4);
    let num_hidden_layers = get_usize(v, &["depth", "num_hidden_layers"]).unwrap_or(32);
    let num_attention_heads = get_usize(v, &["num_heads", "num_attention_heads"]).unwrap_or(16);
    let head_dim = get_usize(v, &["head_dim"])
        .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));
    let patch_size = get_usize(v, &["patch_size"]).unwrap_or(if is_qwen3 { 16 } else { 14 });
    let temporal_patch_size = get_usize(v, &["temporal_patch_size"]).unwrap_or(2);
    let num_channels = get_usize(v, &["in_chans", "in_channels", "num_channels"]).unwrap_or(3);
    let spatial_merge_size = get_usize(v, &["spatial_merge_size"]).unwrap_or(2);
    let image_size = get_usize(v, &["image_size"]).unwrap_or(patch_size * spatial_merge_size * 16);

    let act_str = v
        .get("hidden_act")
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase);
    let mlp = match act_str.as_deref() {
        Some("silu" | "swiglu") => VisionMlpKind::SwiGlu,
        Some(s) if s.contains("gelu") => VisionMlpKind::Gelu,
        _ => {
            if is_qwen3 {
                VisionMlpKind::Gelu
            } else {
                VisionMlpKind::SwiGlu
            }
        }
    };
    let eps = get_f32(v, &["rms_norm_eps", "layer_norm_eps", "norm_eps"]).unwrap_or(1e-6);
    let norm = match v
        .get("norm_type")
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("layernorm" | "layer_norm") => VisionNormKind::LayerNorm { eps },
        Some("rmsnorm" | "rms_norm") => VisionNormKind::RmsNorm { eps },
        _ => {
            if is_qwen3 || v.contains_key("layer_norm_eps") {
                VisionNormKind::LayerNorm { eps }
            } else {
                VisionNormKind::RmsNorm { eps }
            }
        }
    };

    let rope_theta = Some(get_f32(v, &["rope_theta"]).unwrap_or(10_000.0));
    let num_position_embeddings = get_usize(v, &["num_position_embeddings"]);
    let out_hidden_size = get_usize(v, &["out_hidden_size"]).or(out_hidden_from_root);
    let projector_kind = Some(VisionProjectorKind::SpatialMergeMlp {
        spatial_merge_size,
        activation: VisionProjectorActivation::Gelu,
    });
    let default_mean = if is_qwen3 {
        [0.5, 0.5, 0.5]
    } else {
        [0.481_454_66, 0.457_827_5, 0.408_210_73]
    };
    let default_std = if is_qwen3 {
        [0.5, 0.5, 0.5]
    } else {
        [0.268_629_54, 0.261_302_6, 0.275_777_1]
    };
    let factor = patch_size.saturating_mul(spatial_merge_size).max(1);
    let default_min_pixels = factor.saturating_mul(factor).saturating_mul(4);
    let default_max_pixels = factor.saturating_mul(factor).saturating_mul(16384);

    Ok(VisionTowerConfig {
        architecture: VisionArchitecture::QwenNaViT,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        head_dim,
        patch_size,
        temporal_patch_size,
        num_channels,
        image_size,
        spatial_merge_size,
        norm,
        mlp,
        qkv_bias: get_bool(v, &["qkv_bias"]).unwrap_or(true),
        proj_bias: get_bool(v, &["proj_bias"]).unwrap_or(true),
        patch_embed_bias: get_bool(v, &["patch_embed_bias"]).unwrap_or(is_qwen3),
        rope_theta,
        num_position_embeddings,
        use_post_norm: get_bool(v, &["use_post_norm"]).unwrap_or(false),
        out_hidden_size,
        projector_kind,
        image_mean: get_f32_3(v, "image_mean").unwrap_or(default_mean),
        image_std: get_f32_3(v, "image_std").unwrap_or(default_std),
        min_pixels: get_usize(v, &["min_pixels"]).unwrap_or(default_min_pixels),
        max_pixels: get_usize(v, &["max_pixels"]).unwrap_or(default_max_pixels),
    })
}

fn parse_pixtral(
    v: &serde_json::Map<String, Value>,
    out_hidden_from_root: Option<usize>,
) -> Result<VisionTowerConfig> {
    let hidden_size = get_usize(v, &["hidden_size"]).unwrap_or(1024);
    let intermediate_size = get_usize(v, &["intermediate_size"]).unwrap_or(4096);
    let num_hidden_layers = get_usize(v, &["num_hidden_layers", "depth"]).unwrap_or(24);
    let num_attention_heads = get_usize(v, &["num_attention_heads", "num_heads"]).unwrap_or(16);
    let head_dim = get_usize(v, &["head_dim"])
        .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));
    let patch_size = get_usize(v, &["patch_size"]).unwrap_or(16);
    let image_size = get_usize(v, &["image_size"]).unwrap_or(1024);
    let num_channels = get_usize(v, &["num_channels", "in_channels"]).unwrap_or(3);
    let eps = get_f32(v, &["rms_norm_eps", "norm_eps"]).unwrap_or(1e-5);
    let rope_theta = Some(get_f32(v, &["rope_theta"]).unwrap_or(10_000.0));
    let out_hidden_size = get_usize(v, &["out_hidden_size"]).or(out_hidden_from_root);
    let projector_kind = out_hidden_size.map(|_| VisionProjectorKind::Mlp2Layer {
        activation: VisionProjectorActivation::Gelu,
    });

    Ok(VisionTowerConfig {
        architecture: VisionArchitecture::PixtralVit,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        head_dim,
        patch_size,
        temporal_patch_size: 1,
        num_channels,
        image_size,
        spatial_merge_size: 1,
        norm: VisionNormKind::RmsNorm { eps },
        mlp: VisionMlpKind::SwiGlu,
        qkv_bias: get_bool(v, &["qkv_bias"]).unwrap_or(false),
        proj_bias: get_bool(v, &["proj_bias"]).unwrap_or(false),
        patch_embed_bias: get_bool(v, &["patch_embed_bias"]).unwrap_or(false),
        rope_theta,
        num_position_embeddings: None,
        use_post_norm: get_bool(v, &["use_post_norm"]).unwrap_or(false),
        out_hidden_size,
        projector_kind,
        image_mean: get_f32_3(v, "image_mean").unwrap_or([0.481_454_66, 0.457_827_5, 0.408_210_73]),
        image_std: get_f32_3(v, "image_std").unwrap_or([0.268_629_54, 0.261_302_6, 0.275_777_1]),
        min_pixels: patch_size.saturating_mul(patch_size),
        max_pixels: image_size.saturating_mul(image_size),
    })
}

pub(crate) fn integer_sqrt(n: usize) -> Option<usize> {
    if n == 0 {
        return None;
    }
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let r = (n as f64).sqrt().round() as usize;
    if r.checked_mul(r) == Some(n) {
        Some(r)
    } else {
        None
    }
}

fn get_usize(map: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<usize> {
    for &k in keys {
        if let Some(val) = map.get(k).and_then(Value::as_u64) {
            return usize::try_from(val).ok();
        }
    }
    None
}

fn get_f32(map: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<f32> {
    for &k in keys {
        if let Some(val) = map.get(k).and_then(Value::as_f64) {
            #[allow(clippy::cast_possible_truncation)]
            return Some(val as f32);
        }
    }
    None
}

fn get_bool(map: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<bool> {
    for &k in keys {
        if let Some(val) = map.get(k).and_then(Value::as_bool) {
            return Some(val);
        }
    }
    None
}

fn get_f32_3(map: &serde_json::Map<String, Value>, key: &str) -> Option<[f32; 3]> {
    let arr = map.get(key)?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ])
}
