//! Qwen3 configuration, `DecoderBlueprint` bridge, and shared MLX-affine arena planning helpers.

use std::{fs, path::Path, sync::Arc};

use half::f16;
use safetensors::Dtype;
use serde::Deserialize;
use tensa_core::{ArenaWeightSpan, Backend, DeviceBuffer, SafetensorsRepo, UnifiedArenaBuilder};
use tensa_model_kit::{
    BlueprintDecoderModel, BlueprintOpsBackend, DecoderBlueprint, ModelWeightLoader,
};
use tensa_ops::LoadTimeQuantBits;

use crate::error::{Qwen3Error, Result};

/// Quantization section inside `config.json` (`quantization` or `quantization_config`).
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
pub struct QuantConfig {
    /// Linear layer weight bit width (`3`, `4`, `6`, or `8`).
    #[serde(default = "default_bits")]
    pub bits: u32,
    /// Affine quantization group size (`32`, `64`, or `128`).
    #[serde(default = "default_group_size")]
    pub group_size: u32,
    /// Optional separate bit width for `embed_tokens` / `lm_head`.
    #[serde(default)]
    pub embed_bits: Option<u32>,
    /// Optional separate group size for `embed_tokens` / `lm_head`.
    #[serde(default)]
    pub embed_group_size: Option<u32>,
}

const fn default_bits() -> u32 {
    4
}
const fn default_group_size() -> u32 {
    64
}
const fn default_head_dim() -> usize {
    128
}
const fn default_eps() -> f32 {
    1e-6
}
const fn default_rope_theta() -> f32 {
    1_000_000.0
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 64,
            embed_bits: Some(8),
            embed_group_size: None,
        }
    }
}

/// Standard Qwen3 Transformer architecture hyperparameters parsed from `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3Config {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension.
    pub intermediate_size: usize,
    /// Number of Transformer layers.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (GQA).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128` on Qwen3; falls back to `hidden_size / num_attention_heads`).
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// `RMSNorm` numerical stability epsilon.
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    /// `RoPE` base frequency theta.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Optional `tie_word_embeddings` flag.
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    /// Native `mlx-lm` quantization metadata.
    #[serde(default)]
    pub quantization: Option<QuantConfig>,
    /// Alternate `HuggingFace` quantization metadata field.
    #[serde(default)]
    pub quantization_config: Option<QuantConfig>,
}

impl Qwen3Config {
    /// Returns effective quantization config (`quantization`, then `quantization_config`, else
    /// default).
    #[must_use]
    pub fn effective_quant(&self) -> QuantConfig {
        self.quantization
            .or(self.quantization_config)
            .unwrap_or_default()
    }

    /// Returns effective per-head dimension.
    #[must_use]
    pub const fn effective_head_dim(&self) -> usize {
        if self.head_dim > 0 {
            self.head_dim
        } else if let Some(hd) = self.hidden_size.checked_div(self.num_attention_heads) {
            hd
        } else {
            128
        }
    }

    /// Compiles this `Qwen3Config` into a validated `tensa-model-kit` [`DecoderBlueprint`].
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] if architectural dimensions fail validation.
    pub fn to_decoder_blueprint(
        &self,
        has_qk_norm: bool,
        tie_word_embeddings: bool,
        max_seq_len: usize,
    ) -> Result<DecoderBlueprint> {
        let cfg = serde_json::json!({
            "model_type": "qwen3",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.effective_head_dim(),
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "use_qk_norm": has_qk_norm,
            "tie_word_embeddings": tie_word_embeddings,
            "max_position_embeddings": max_seq_len.max(32_768),
        });
        Ok(DecoderBlueprint::from_hf_config_json(&cfg.to_string())?)
    }
}

#[allow(clippy::disallowed_methods)]
pub(crate) fn load_qwen3_blueprint_auto<B: BlueprintOpsBackend>(
    ctx: Arc<B>,
    model_dir: &Path,
    explicit_st_file: Option<&Path>,
    max_seq_len: usize,
) -> Result<(Qwen3Config, Arc<BlueprintDecoderModel<B>>)> {
    let cfg_path = model_dir.join("config.json");
    let config: Qwen3Config = serde_json::from_str(&fs::read_to_string(&cfg_path)?)
        .map_err(|e| Qwen3Error::Weights(format!("invalid {}: {e}", cfg_path.display())))?;
    let loader = match explicit_st_file {
        Some(st) => ModelWeightLoader::open_file(Arc::clone(&ctx), st)?,
        None => ModelWeightLoader::open_auto(Arc::clone(&ctx), model_dir)?,
    };
    let has_qk_norm = loader.contains("model.layers.0.self_attn.q_norm.weight")
        && loader.contains("model.layers.0.self_attn.k_norm.weight");
    let tie = config.tie_word_embeddings.unwrap_or_else(|| {
        !loader.contains("lm_head.weight") && !loader.contains("lm_head.qweight")
    });
    let bp = config.to_decoder_blueprint(has_qk_norm, tie, max_seq_len)?;
    let model = BlueprintDecoderModel::load_with_spec(ctx, bp, loader, LoadTimeQuantBits::None)?;
    Ok((config, Arc::new(model)))
}

// ---------------------------------------------------------------------------
// Shared FP16 / MLX-affine UnifiedArenaBuilder helpers (used by `tensa-qwen3-asr`)
// ---------------------------------------------------------------------------

/// 256-byte-aligned byte span `(offset, len)` inside a unified weight arena buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightSpan {
    /// 256-byte aligned byte offset inside the arena.
    pub offset: usize,
    /// Logical byte length of the tensor.
    pub len: usize,
}

impl From<ArenaWeightSpan> for WeightSpan {
    fn from(span: ArenaWeightSpan) -> Self {
        Self {
            offset: span.offset,
            len: span.len_bytes,
        }
    }
}

impl WeightSpan {
    /// Borrows this span from `arena` as a bounds-checked backend view.
    ///
    /// # Errors
    /// Returns [`Qwen3Error::Backend`] if the span exceeds `arena` bounds.
    #[inline]
    pub fn view<B: Backend>(self, arena: &B::Buffer) -> Result<B::View<'_>> {
        Ok(arena.slice(self.offset, self.len)?)
    }
}

/// MLX-affine group-quantized linear projection stored inside a unified weight arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantLinear {
    /// Packed quantized weight bytes.
    pub w_q: WeightSpan,
    /// Per-group FP16 scales.
    pub scales: WeightSpan,
    /// Per-group FP16 biases.
    pub biases: WeightSpan,
    /// Output dimension `N`.
    pub out_dim: u32,
    /// Input dimension `K`.
    pub in_dim: u32,
    /// Quantization bit width (`3`, `4`, `6`, or `8`).
    pub bits: u32,
    /// Affine quantization group size.
    pub group_size: u32,
}

/// Converts raw bytes of an `F16`, `BF16`, or `F32` tensor into validated finite FP16 bytes.
///
/// # Errors
/// Returns [`Qwen3Error::Weights`] on unsupported dtype or non-finite FP16 conversion overflow.
pub fn convert_bytes_to_f16(name: &str, dtype: Dtype, data: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        Dtype::F16 => Ok(data.to_vec()),
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(data.len());
            for &pair in data.as_chunks::<2>().0 {
                let h = f16::from_f32(f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16));
                if !h.is_finite() {
                    return Err(Qwen3Error::Weights(format!(
                        "BF16->FP16 overflow on `{name}`"
                    )));
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(data.len() / 2);
            for &quad in data.as_chunks::<4>().0 {
                let h = f16::from_f32(f32::from_le_bytes(quad));
                if !h.is_finite() {
                    return Err(Qwen3Error::Weights(format!(
                        "F32->FP16 overflow on `{name}`"
                    )));
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(Qwen3Error::Weights(format!(
            "expected float dtype on `{name}`, got {other:?}"
        ))),
    }
}

fn require_meta_dtype<'a>(
    repo: &'a SafetensorsRepo,
    name: &str,
    u32_only: bool,
) -> Result<&'a [usize]> {
    let meta = repo
        .meta(name)
        .ok_or_else(|| Qwen3Error::Weights(format!("missing `{name}`")))?;
    let ok = if u32_only {
        meta.dtype == Dtype::U32
    } else {
        matches!(meta.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32)
    };
    if !ok {
        return Err(Qwen3Error::Weights(format!(
            "unexpected dtype {:?} on `{name}`",
            meta.dtype
        )));
    }
    Ok(&meta.shape)
}

fn validate_quant_shapes(
    prefix: &str,
    w: &[usize],
    s: &[usize],
    b: &[usize],
    bits: u32,
    gs: u32,
) -> Result<(usize, usize)> {
    let in_dim = (matches!(bits, 3 | 4 | 6 | 8)
        && gs > 0
        && w.len() == 2
        && s.len() == 2
        && b.len() == 2
        && w[0] > 0
        && w[0] == s[0]
        && s == b)
        .then(|| s[1].checked_mul(gs as usize))
        .flatten()
        .filter(|&d| d > 0)
        .ok_or_else(|| Qwen3Error::Weights(format!("invalid quant geometry for `{prefix}`")))?;
    let total_bits = in_dim
        .checked_mul(bits as usize)
        .ok_or_else(|| Qwen3Error::Weights("bit overflow".into()))?;
    if !total_bits.is_multiple_of(32) || w[1] != total_bits / 32 {
        return Err(Qwen3Error::Weights(format!(
            "packed width mismatch for `{prefix}`"
        )));
    }
    Ok((w[0], s[1]))
}

/// Plans one (optionally row-fused) MLX-affine quantized linear projection into `builder`.
///
/// # Errors
/// Returns [`Qwen3Error`] on missing tensor, dtype/rank mismatch, or incompatible dims.
pub fn plan_quant_linear(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    prefixes: &[String],
    bits: u32,
    group_size: u32,
) -> Result<QuantLinear> {
    if prefixes.is_empty() {
        return Err(Qwen3Error::Weights("empty prefix list".into()));
    }
    let (mut w_names, mut s_names, mut b_names, mut total_out, mut groups) =
        (Vec::new(), Vec::new(), Vec::new(), 0usize, None);
    for p in prefixes {
        let (wn, sn, bn) = (
            format!("{p}.weight"),
            format!("{p}.scales"),
            format!("{p}.biases"),
        );
        let (rows, g) = validate_quant_shapes(
            p,
            require_meta_dtype(repo, &wn, true)?,
            require_meta_dtype(repo, &sn, false)?,
            require_meta_dtype(repo, &bn, false)?,
            bits,
            group_size,
        )?;
        if groups.is_some_and(|prev| prev != g) {
            return Err(Qwen3Error::Weights(format!(
                "mismatched input dims fusing `{p}`"
            )));
        }
        groups = Some(g);
        total_out = total_out
            .checked_add(rows)
            .ok_or_else(|| Qwen3Error::Weights("out overflow".into()))?;
        w_names.push(wn);
        s_names.push(sn);
        b_names.push(bn);
    }
    fn refs(v: &[String]) -> Vec<&str> {
        v.iter().map(String::as_str).collect()
    }
    let out_dim =
        u32::try_from(total_out).map_err(|_| Qwen3Error::Weights("out_dim overflow".into()))?;
    let in_dim = u32::try_from(groups.unwrap_or(0))
        .ok()
        .and_then(|g| g.checked_mul(group_size))
        .ok_or_else(|| Qwen3Error::Weights("in_dim overflow".into()))?;
    Ok(QuantLinear {
        w_q: builder.push_raw_tensors(repo, &refs(&w_names))?.into(),
        scales: builder.push_tensors_as_f16(repo, &refs(&s_names))?.into(),
        biases: builder.push_tensors_as_f16(repo, &refs(&b_names))?.into(),
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

/// Verifies that `proj` matches expected `(expected_out, expected_in)`.
///
/// # Errors
/// Returns [`Qwen3Error::Weights`] on dimension mismatch.
pub fn require_quant_dims(
    name: &str,
    proj: &QuantLinear,
    expected_out: usize,
    expected_in: usize,
) -> Result<()> {
    let exp_out =
        u32::try_from(expected_out).map_err(|_| Qwen3Error::Weights("out overflow".into()))?;
    let exp_in =
        u32::try_from(expected_in).map_err(|_| Qwen3Error::Weights("in overflow".into()))?;
    if proj.out_dim != exp_out || proj.in_dim != exp_in {
        return Err(Qwen3Error::Weights(format!(
            "`{name}` dims ({}x{}) != ({exp_out}x{exp_in})",
            proj.out_dim, proj.in_dim
        )));
    }
    Ok(())
}

/// Plans a float norm or bias tensor converted to FP16 into `builder`.
///
/// # Errors
/// Returns [`Qwen3Error`] if missing or non-float.
pub fn plan_f16_norm(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    name: &str,
) -> Result<WeightSpan> {
    let _ = require_meta_dtype(repo, name, false)?;
    Ok(builder.push_tensors_as_f16(repo, &[name])?.into())
}

/// Plans a 1D float norm/bias tensor of exact length `expected_len` converted to FP16.
///
/// # Errors
/// Returns [`Qwen3Error`] if missing, non-float, or shape `!= [expected_len]`.
pub fn plan_f16_norm_exact(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    name: &str,
    expected_len: usize,
) -> Result<WeightSpan> {
    let shape = require_meta_dtype(repo, name, false)?;
    if shape != [expected_len] {
        return Err(Qwen3Error::Weights(format!(
            "`{name}` shape {shape:?} != [{expected_len}]"
        )));
    }
    Ok(builder.push_tensors_as_f16(repo, &[name])?.into())
}
