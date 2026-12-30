//! Single-buffer MLX-affine quantized Qwen3 weight loader built on
//! [`tensa_core::SafetensorsRepo`] and [`tensa_core::UnifiedArenaBuilder`] (`clade:DES-509`).
//!
//! Packs every model tensor — including row-fused `qkv_proj` and row-interleaved `gate_up_proj` —
//! into one 256-byte-aligned device buffer via direct `pread` with zero `unsafe` code.

use std::{fs, path::Path};

use half::f16;
use safetensors::Dtype;
use serde::Deserialize;
use tensa_core::{ArenaWeightSpan, Backend, DeviceBuffer, SafetensorsRepo, UnifiedArenaBuilder};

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
    /// Optional separate bit width for `embed_tokens` / `lm_head` (`4`, `6`, or `8`).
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
    /// Vocabulary size (e.g. `51648` or `151936`).
    pub vocab_size: usize,
    /// Model hidden dimension (e.g. `1024`, `2048`, `2560`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (e.g. `3072`, `6144`, `9728`).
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
    /// Returns effective quantization config (`quantization`, then `quantization_config`, then
    /// default 4-bit linear / 8-bit embedding `group_size = 64`).
    #[must_use]
    pub fn effective_quant(&self) -> QuantConfig {
        self.quantization
            .or(self.quantization_config)
            .unwrap_or_default()
    }

    /// Returns effective per-head dimension (`head_dim` if non-zero, otherwise
    /// `hidden_size / num_attention_heads`).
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
    ///
    /// Returns [`Qwen3Error::Backend`] if the span exceeds `arena` bounds.
    #[inline]
    pub fn view<B: Backend>(self, arena: &B::Buffer) -> Result<B::View<'_>> {
        Ok(arena.slice(self.offset, self.len)?)
    }
}

/// MLX-affine group-quantized linear projection stored inside a unified weight arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantLinear {
    /// Packed quantized weight bytes (`[out_dim, in_dim * bits / 8]`).
    pub w_q: WeightSpan,
    /// Per-group FP16 scales (`[out_dim, in_dim / group_size]`).
    pub scales: WeightSpan,
    /// Per-group FP16 biases (`[out_dim, in_dim / group_size]`).
    pub biases: WeightSpan,
    /// Output dimension `N`.
    pub out_dim: u32,
    /// Input dimension `K`.
    pub in_dim: u32,
    /// Quantization bit width (`3`, `4`, `6`, or `8`).
    pub bits: u32,
    /// Affine quantization group size (`32`, `64`, or `128`).
    pub group_size: u32,
}

/// One fused Qwen3 Transformer layer addressed into a unified weight arena.
#[derive(Debug, Clone, Copy)]
pub struct Qwen3LayerWeights {
    /// Pre-attention FP16 `RMSNorm` weights `[hidden_size]`.
    pub input_norm: WeightSpan,
    /// Fused `[q_proj; k_proj; v_proj]` quantized projection `[q_dim + 2*kv_dim, hidden_size]`.
    pub qkv_proj: QuantLinear,
    /// Per-head FP16 Q `RMSNorm` weights `[head_dim]` (dummy valid span when `!has_qk_norm`).
    pub q_norm: WeightSpan,
    /// Per-head FP16 K `RMSNorm` weights `[head_dim]` (dummy valid span when `!has_qk_norm`).
    pub k_norm: WeightSpan,
    /// Whether this layer applies per-head QK `RMSNorm` before `RoPE`.
    pub has_qk_norm: bool,
    /// Attention output quantized projection `[hidden_size, q_dim]`.
    pub o_proj: QuantLinear,
    /// Post-attention FP16 `RMSNorm` weights `[hidden_size]`.
    pub post_attn_norm: WeightSpan,
    /// Row-interleaved `[gate_0, up_0, ...]` quantized projection `[2*intermediate_size,
    /// hidden_size]`.
    pub gate_up_proj: QuantLinear,
    /// MLP down quantized projection `[hidden_size, intermediate_size]`.
    pub down_proj: QuantLinear,
}

/// Full quantized Qwen3 weight bundle packed into a single contiguous GPU buffer.
#[derive(Debug)]
pub struct LoadedQwen3Weights<B: Backend> {
    /// Parsed model architecture configuration.
    pub config: Qwen3Config,
    /// Single unified GPU buffer holding all weights.
    pub weight_arena: B::Buffer,
    /// Group-quantized token embeddings `[vocab_size, hidden_size]`.
    pub embed_tokens: QuantLinear,
    /// Optional untied LM head `[vocab_size, hidden_size]` (`None` = tied to `embed_tokens`).
    pub lm_head: Option<QuantLinear>,
    /// Transformer layers (`0..num_hidden_layers`).
    pub layers: Vec<Qwen3LayerWeights>,
    /// Final FP16 `RMSNorm` weights `[hidden_size]`.
    pub final_norm: WeightSpan,
    /// Total packed GPU weight bytes.
    pub weight_bytes: usize,
}

impl<B: Backend> LoadedQwen3Weights<B> {
    /// Returns the active LM head projection (`lm_head` if untied, otherwise `embed_tokens`).
    #[must_use]
    pub const fn lm_head_weights(&self) -> &QuantLinear {
        match &self.lm_head {
            Some(h) => h,
            None => &self.embed_tokens,
        }
    }
}

/// Converts raw bytes of an `F16`, `BF16`, or `F32` tensor into validated finite FP16 bytes.
///
/// # Errors
///
/// Returns [`Qwen3Error::Weights`] on unsupported dtype or non-finite FP16 conversion overflow.
pub fn convert_bytes_to_f16(name: &str, dtype: Dtype, data: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        Dtype::F16 => Ok(data.to_vec()),
        Dtype::BF16 => {
            let mut out = vec![0u8; data.len()];
            let mut has_non_finite = false;
            for (dst_pair, &src_pair) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(data.as_chunks::<2>().0)
            {
                let v = f32::from_bits(u32::from(u16::from_le_bytes(src_pair)) << 16);
                let h_bits = f16::from_f32(v).to_bits();
                has_non_finite |= (h_bits & 0x7C00) == 0x7C00;
                *dst_pair = h_bits.to_le_bytes();
            }
            if has_non_finite {
                return Err(Qwen3Error::Weights(format!(
                    "BF16->FP16 overflow/NaN on tensor `{name}`"
                )));
            }
            Ok(out)
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(data.len() / 2);
            for &quad in data.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(quad);
                let h = f16::from_f32(v);
                if !h.is_finite() {
                    return Err(Qwen3Error::Weights(format!(
                        "F32->FP16 overflow on tensor `{name}` (value={v})"
                    )));
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(Qwen3Error::Weights(format!(
            "tensor `{name}` expected float dtype (F16/BF16/F32), got {other:?}"
        ))),
    }
}

fn require_u32_meta<'a>(repo: &'a SafetensorsRepo, name: &str) -> Result<&'a [usize]> {
    let meta = repo
        .meta(name)
        .ok_or_else(|| Qwen3Error::Weights(format!("missing tensor `{name}`")))?;
    if meta.dtype != Dtype::U32 {
        return Err(Qwen3Error::Weights(format!(
            "tensor `{name}` expected dtype U32, got {:?}",
            meta.dtype
        )));
    }
    Ok(&meta.shape)
}

fn require_float_meta<'a>(repo: &'a SafetensorsRepo, name: &str) -> Result<&'a [usize]> {
    let meta = repo
        .meta(name)
        .ok_or_else(|| Qwen3Error::Weights(format!("missing tensor `{name}`")))?;
    if !matches!(meta.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
        return Err(Qwen3Error::Weights(format!(
            "tensor `{name}` expected float dtype (F16/BF16/F32), got {:?}",
            meta.dtype
        )));
    }
    Ok(&meta.shape)
}

fn validate_quant_tensor_shapes(
    prefix: &str,
    w_shape: &[usize],
    s_shape: &[usize],
    b_shape: &[usize],
    bits: u32,
    group_size: u32,
) -> Result<(usize, usize)> {
    if !matches!(bits, 3 | 4 | 6 | 8) || group_size == 0 {
        return Err(Qwen3Error::Weights(format!(
            "unsupported quantization (bits={bits}, group_size={group_size}) for `{prefix}`"
        )));
    }
    if w_shape.len() != 2 || s_shape.len() != 2 || b_shape.len() != 2 {
        return Err(Qwen3Error::Weights(format!(
            "expected 2D quantized tensors for `{prefix}`: w={w_shape:?}, s={s_shape:?}, \
             b={b_shape:?}"
        )));
    }
    if w_shape[0] == 0 || w_shape[0] != s_shape[0] || s_shape != b_shape {
        return Err(Qwen3Error::Weights(format!(
            "mismatched quantized tensor shapes for `{prefix}`: w={w_shape:?}, s={s_shape:?}, \
             b={b_shape:?}"
        )));
    }
    let in_groups = s_shape[1];
    let in_dim = in_groups
        .checked_mul(group_size as usize)
        .filter(|&d| d > 0)
        .ok_or_else(|| {
            Qwen3Error::Weights(format!(
                "invalid quantized input dimension for `{prefix}`: s={s_shape:?}, g={group_size}"
            ))
        })?;
    let total_bits = in_dim.checked_mul(bits as usize).ok_or_else(|| {
        Qwen3Error::Weights(format!("quantized bit-count overflow for `{prefix}`"))
    })?;
    if !total_bits.is_multiple_of(32) || w_shape[1] != total_bits / 32 {
        return Err(Qwen3Error::Weights(format!(
            "packed weight width mismatch for `{prefix}`: w={w_shape:?}, s={s_shape:?}, \
             bits={bits}, g={group_size} (expected packed cols={})",
            total_bits / 32
        )));
    }
    Ok((w_shape[0], in_groups))
}

/// Plans one (optionally row-fused) MLX-affine quantized linear projection into `builder`.
///
/// # Errors
///
/// Returns [`Qwen3Error`] if any tensor is missing, has wrong dtype/rank, or has mismatched dims.
pub fn plan_quant_linear(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    prefixes: &[String],
    bits: u32,
    group_size: u32,
) -> Result<QuantLinear> {
    if prefixes.is_empty() {
        return Err(Qwen3Error::Weights(
            "plan_quant_linear called with empty prefix list".to_owned(),
        ));
    }
    let mut w_names = Vec::with_capacity(prefixes.len());
    let mut s_names = Vec::with_capacity(prefixes.len());
    let mut b_names = Vec::with_capacity(prefixes.len());
    let mut total_out = 0usize;
    let mut common_in_groups: Option<usize> = None;

    for prefix in prefixes {
        let wn = format!("{prefix}.weight");
        let sn = format!("{prefix}.scales");
        let bn = format!("{prefix}.biases");
        let w_shape = require_u32_meta(repo, &wn)?;
        let s_shape = require_float_meta(repo, &sn)?;
        let b_shape = require_float_meta(repo, &bn)?;
        let (rows, in_groups) =
            validate_quant_tensor_shapes(prefix, w_shape, s_shape, b_shape, bits, group_size)?;
        if let Some(prev) = common_in_groups {
            if prev != in_groups {
                return Err(Qwen3Error::Weights(format!(
                    "mismatched input dims while fusing `{prefix}`"
                )));
            }
        } else {
            common_in_groups = Some(in_groups);
        }
        total_out = total_out
            .checked_add(rows)
            .ok_or_else(|| Qwen3Error::Weights("total_out overflow".to_owned()))?;
        w_names.push(wn);
        s_names.push(sn);
        b_names.push(bn);
    }

    let out_dim =
        u32::try_from(total_out).map_err(|_| Qwen3Error::Weights("out_dim overflow".to_owned()))?;
    let in_dim = u32::try_from(common_in_groups.unwrap_or(0))
        .ok()
        .and_then(|g| g.checked_mul(group_size))
        .ok_or_else(|| Qwen3Error::Weights("in_dim overflow".to_owned()))?;

    let w_refs: Vec<&str> = w_names.iter().map(String::as_str).collect();
    let s_refs: Vec<&str> = s_names.iter().map(String::as_str).collect();
    let b_refs: Vec<&str> = b_names.iter().map(String::as_str).collect();

    let w_q = builder.push_raw_tensors(repo, &w_refs)?.into();
    let scales = builder.push_tensors_as_f16(repo, &s_refs)?.into();
    let biases = builder.push_tensors_as_f16(repo, &b_refs)?.into();
    Ok(QuantLinear {
        w_q,
        scales,
        biases,
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

fn interleave_rows(a: &[u8], b: &[u8], rows: usize) -> Vec<u8> {
    let row_bytes = a.len() / rows;
    let mut merged = Vec::with_capacity(a.len() + b.len());
    for r in 0..rows {
        merged.extend_from_slice(&a[r * row_bytes..(r + 1) * row_bytes]);
        merged.extend_from_slice(&b[r * row_bytes..(r + 1) * row_bytes]);
    }
    merged
}

fn read_u32_vec(repo: &SafetensorsRepo, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
    let (meta, bytes) = repo
        .read_vec(name)
        .map_err(|_| Qwen3Error::Weights(format!("missing tensor `{name}`")))?;
    if meta.dtype != Dtype::U32 {
        return Err(Qwen3Error::Weights(format!(
            "tensor `{name}` expected dtype U32, got {:?}",
            meta.dtype
        )));
    }
    Ok((meta.shape.clone(), bytes))
}

fn read_f16_vec(repo: &SafetensorsRepo, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
    let (meta, raw) = repo
        .read_vec(name)
        .map_err(|_| Qwen3Error::Weights(format!("missing tensor `{name}`")))?;
    let shape = meta.shape.clone();
    let bytes = convert_bytes_to_f16(name, meta.dtype, &raw)?;
    Ok((shape, bytes))
}

/// Plans row-interleaved `[gate_0, up_0, gate_1, up_1, ...]` quantized MLP weights into `builder`.
///
/// # Errors
///
/// Returns [`Qwen3Error`] if tensors are missing or gate/up shapes mismatch.
pub fn plan_interleaved_gate_up(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    gate_prefix: &str,
    up_prefix: &str,
    bits: u32,
    group_size: u32,
) -> Result<QuantLinear> {
    let (gate_w_shape, gate_w_bytes) = read_u32_vec(repo, &format!("{gate_prefix}.weight"))?;
    let (gate_scale_shape, gate_scale_bytes) =
        read_f16_vec(repo, &format!("{gate_prefix}.scales"))?;
    let (gate_bias_shape, gate_bias_bytes) = read_f16_vec(repo, &format!("{gate_prefix}.biases"))?;
    let (up_w_shape, up_w_bytes) = read_u32_vec(repo, &format!("{up_prefix}.weight"))?;
    let (up_scale_shape, up_scale_bytes) = read_f16_vec(repo, &format!("{up_prefix}.scales"))?;
    let (up_bias_shape, up_bias_bytes) = read_f16_vec(repo, &format!("{up_prefix}.biases"))?;

    validate_quant_tensor_shapes(
        gate_prefix,
        &gate_w_shape,
        &gate_scale_shape,
        &gate_bias_shape,
        bits,
        group_size,
    )?;
    validate_quant_tensor_shapes(
        up_prefix,
        &up_w_shape,
        &up_scale_shape,
        &up_bias_shape,
        bits,
        group_size,
    )?;

    if gate_w_shape != up_w_shape
        || gate_scale_shape != up_scale_shape
        || gate_bias_shape != up_bias_shape
    {
        return Err(Qwen3Error::Weights(format!(
            "mismatched gate/up shapes for `{gate_prefix}` and `{up_prefix}`"
        )));
    }
    let inter = gate_w_shape[0];
    let w_q = builder
        .push_owned_bytes(interleave_rows(&gate_w_bytes, &up_w_bytes, inter))?
        .into();
    let scales = builder
        .push_owned_bytes(interleave_rows(&gate_scale_bytes, &up_scale_bytes, inter))?
        .into();
    let biases = builder
        .push_owned_bytes(interleave_rows(&gate_bias_bytes, &up_bias_bytes, inter))?
        .into();

    let out_dim = u32::try_from(inter * 2)
        .map_err(|_| Qwen3Error::Weights("gate_up out_dim overflow".to_owned()))?;
    let in_dim = u32::try_from(gate_scale_shape[1])
        .ok()
        .and_then(|g| g.checked_mul(group_size))
        .ok_or_else(|| Qwen3Error::Weights("gate_up in_dim overflow".to_owned()))?;

    Ok(QuantLinear {
        w_q,
        scales,
        biases,
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

/// Verifies that a planned [`QuantLinear`] projection matches expected `(out_dim, in_dim)`.
///
/// # Errors
///
/// Returns [`Qwen3Error::Weights`] if either dimension mismatches.
pub fn require_quant_dims(
    name: &str,
    proj: &QuantLinear,
    expected_out: usize,
    expected_in: usize,
) -> Result<()> {
    let exp_out = u32::try_from(expected_out)
        .map_err(|_| Qwen3Error::Weights(format!("expected out_dim overflow for `{name}`")))?;
    let exp_in = u32::try_from(expected_in)
        .map_err(|_| Qwen3Error::Weights(format!("expected in_dim overflow for `{name}`")))?;
    if proj.out_dim != exp_out || proj.in_dim != exp_in {
        return Err(Qwen3Error::Weights(format!(
            "projection `{name}` dimension mismatch: got ({}x{}), expected ({exp_out}x{exp_in})",
            proj.out_dim, proj.in_dim
        )));
    }
    Ok(())
}

/// Plans a float norm or bias tensor converted to FP16 into `builder`.
///
/// # Errors
///
/// Returns [`Qwen3Error`] if the tensor is missing or not float-typed.
pub fn plan_f16_norm(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    name: &str,
) -> Result<WeightSpan> {
    let _ = require_float_meta(repo, name)?;
    Ok(builder.push_tensors_as_f16(repo, &[name])?.into())
}

/// Plans a 1D float norm/bias tensor of exact length `expected_len`, converted to FP16.
///
/// # Errors
///
/// Returns [`Qwen3Error`] if the tensor is missing, not float-typed, or has shape `!=
/// [expected_len]`.
pub fn plan_f16_norm_exact(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    name: &str,
    expected_len: usize,
) -> Result<WeightSpan> {
    let shape = require_float_meta(repo, name)?;
    if shape != [expected_len] {
        return Err(Qwen3Error::Weights(format!(
            "tensor `{name}` shape mismatch: got {shape:?}, expected [{expected_len}]"
        )));
    }
    Ok(builder.push_tensors_as_f16(repo, &[name])?.into())
}

#[derive(Debug, Clone, Copy)]
struct ValidatedQwen3Dims {
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
}

fn validate_qwen3_config(cfg: &Qwen3Config) -> Result<ValidatedQwen3Dims> {
    let head_dim = cfg.effective_head_dim();
    if cfg.vocab_size == 0
        || cfg.hidden_size == 0
        || cfg.intermediate_size == 0
        || cfg.num_hidden_layers == 0
        || cfg.num_attention_heads == 0
        || cfg.num_key_value_heads == 0
        || head_dim == 0
        || !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
    {
        return Err(Qwen3Error::Weights(format!(
            "invalid Qwen3Config dimensions: vocab={}, hidden={}, inter={}, layers={}, \
             heads={}/{}, head_dim={head_dim}",
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_hidden_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads
        )));
    }
    let q_dim = cfg
        .num_attention_heads
        .checked_mul(head_dim)
        .ok_or_else(|| Qwen3Error::Weights("q_dim overflow".to_owned()))?;
    let kv_dim = cfg
        .num_key_value_heads
        .checked_mul(head_dim)
        .ok_or_else(|| Qwen3Error::Weights("kv_dim overflow".to_owned()))?;
    Ok(ValidatedQwen3Dims {
        head_dim,
        q_dim,
        kv_dim,
    })
}

fn require_quant_rows(repo: &SafetensorsRepo, prefix: &str, expected_rows: usize) -> Result<()> {
    let w_shape = require_u32_meta(repo, &format!("{prefix}.weight"))?;
    if w_shape.len() != 2 || w_shape[0] != expected_rows {
        return Err(Qwen3Error::Weights(format!(
            "projection `{prefix}` row mismatch: got {w_shape:?}, expected {expected_rows} rows"
        )));
    }
    Ok(())
}

fn plan_qwen3_layer(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    cfg: &Qwen3Config,
    dims: ValidatedQwen3Dims,
    idx: usize,
    linear_bits: u32,
    group_size: u32,
) -> Result<Qwen3LayerWeights> {
    let p = format!("model.layers.{idx}");
    if repo.contains(&format!("{p}.self_attn.q_proj.bias"))
        || repo.contains(&format!("{p}.self_attn.k_proj.bias"))
        || repo.contains(&format!("{p}.self_attn.v_proj.bias"))
    {
        return Err(Qwen3Error::Weights(format!(
            "layer {idx} has attention biases (unsupported by Qwen3 path)"
        )));
    }
    let input_norm = plan_f16_norm_exact(
        builder,
        repo,
        &format!("{p}.input_layernorm.weight"),
        cfg.hidden_size,
    )?;
    let qp = format!("{p}.self_attn.q_proj");
    let kp = format!("{p}.self_attn.k_proj");
    let vp = format!("{p}.self_attn.v_proj");
    require_quant_rows(repo, &qp, dims.q_dim)?;
    require_quant_rows(repo, &kp, dims.kv_dim)?;
    require_quant_rows(repo, &vp, dims.kv_dim)?;
    let qkv_proj = plan_quant_linear(builder, repo, &[qp, kp, vp], linear_bits, group_size)?;
    require_quant_dims(
        &format!("{p}.self_attn.qkv_proj"),
        &qkv_proj,
        dims.q_dim + 2 * dims.kv_dim,
        cfg.hidden_size,
    )?;
    let qn_name = format!("{p}.self_attn.q_norm.weight");
    let kn_name = format!("{p}.self_attn.k_norm.weight");
    let (q_norm, k_norm, has_qk_norm) = if repo.contains(&qn_name) && repo.contains(&kn_name) {
        (
            plan_f16_norm_exact(builder, repo, &qn_name, dims.head_dim)?,
            plan_f16_norm_exact(builder, repo, &kn_name, dims.head_dim)?,
            true,
        )
    } else {
        (input_norm, input_norm, false)
    };
    let o_name = format!("{p}.self_attn.o_proj");
    let o_proj = plan_quant_linear(
        builder,
        repo,
        std::slice::from_ref(&o_name),
        linear_bits,
        group_size,
    )?;
    require_quant_dims(&o_name, &o_proj, cfg.hidden_size, dims.q_dim)?;
    let post_attn_norm = plan_f16_norm_exact(
        builder,
        repo,
        &format!("{p}.post_attention_layernorm.weight"),
        cfg.hidden_size,
    )?;
    let gate_up_proj = plan_interleaved_gate_up(
        builder,
        repo,
        &format!("{p}.mlp.gate_proj"),
        &format!("{p}.mlp.up_proj"),
        linear_bits,
        group_size,
    )?;
    require_quant_dims(
        &format!("{p}.mlp.gate_up_proj"),
        &gate_up_proj,
        cfg.intermediate_size * 2,
        cfg.hidden_size,
    )?;
    let down_name = format!("{p}.mlp.down_proj");
    let down_proj = plan_quant_linear(
        builder,
        repo,
        std::slice::from_ref(&down_name),
        linear_bits,
        group_size,
    )?;
    require_quant_dims(
        &down_name,
        &down_proj,
        cfg.hidden_size,
        cfg.intermediate_size,
    )?;
    Ok(Qwen3LayerWeights {
        input_norm,
        qkv_proj,
        q_norm,
        k_norm,
        has_qk_norm,
        o_proj,
        post_attn_norm,
        gate_up_proj,
        down_proj,
    })
}

fn infer_quant_bits(repo: &SafetensorsRepo, prefix: &str, group_size: u32) -> Result<u32> {
    let w_shape = require_u32_meta(repo, &format!("{prefix}.weight"))?;
    let s_shape = require_float_meta(repo, &format!("{prefix}.scales"))?;
    if w_shape.len() != 2 || s_shape.len() != 2 || s_shape[1] == 0 {
        return Err(Qwen3Error::Weights(format!(
            "invalid quantized weight/scales rank for `{prefix}`"
        )));
    }
    let in_dim = s_shape[1] * (group_size as usize);
    let total_bits = w_shape[1] * 32;
    if in_dim == 0 || !total_bits.is_multiple_of(in_dim) {
        return Err(Qwen3Error::Weights(format!(
            "cannot infer bit width for `{prefix}`: w_shape={w_shape:?}, s_shape={s_shape:?}, \
             g={group_size}"
        )));
    }
    let bits = u32::try_from(total_bits / in_dim)
        .map_err(|_| Qwen3Error::Weights("bits overflow".to_owned()))?;
    if !matches!(bits, 3 | 4 | 6 | 8) {
        return Err(Qwen3Error::Weights(format!(
            "unsupported quantized bit width {bits} on `{prefix}` (expected 3, 4, 6, or 8)"
        )));
    }
    Ok(bits)
}

/// Loads a quantized Qwen3 model directory (`config.json` + single or sharded `.safetensors`, or
/// an explicit `explicit_st_file`) into ONE contiguous GPU buffer on `dev`.
///
/// # Errors
///
/// Returns [`Qwen3Error`] if config or weights are missing, unsupported, or GPU allocation fails.
#[allow(clippy::disallowed_methods)]
pub fn load_qwen3_weights<B: Backend>(
    dev: &B,
    model_dir: &Path,
    explicit_st_file: Option<&Path>,
) -> Result<LoadedQwen3Weights<B>> {
    let cfg_path = model_dir.join("config.json");
    let cfg_raw = fs::read_to_string(&cfg_path)?;
    let config: Qwen3Config = serde_json::from_str(&cfg_raw)
        .map_err(|e| Qwen3Error::Weights(format!("invalid {}: {e}", cfg_path.display())))?;
    let dims = validate_qwen3_config(&config)?;

    let repo = if let Some(st_file) = explicit_st_file {
        SafetensorsRepo::open_file(st_file)?
    } else {
        SafetensorsRepo::open(model_dir)?
    };

    let qcfg = config.effective_quant();
    let linear_bits = infer_quant_bits(&repo, "model.layers.0.self_attn.q_proj", qcfg.group_size)
        .unwrap_or(qcfg.bits);
    let embed_group = qcfg.embed_group_size.unwrap_or(qcfg.group_size);
    let embed_bits = infer_quant_bits(&repo, "model.embed_tokens", embed_group)
        .unwrap_or_else(|_| qcfg.embed_bits.unwrap_or(qcfg.bits));

    let mut builder = UnifiedArenaBuilder::new();
    let embed_tokens = plan_quant_linear(
        &mut builder,
        &repo,
        &["model.embed_tokens".to_owned()],
        embed_bits,
        embed_group,
    )?;
    require_quant_dims(
        "model.embed_tokens",
        &embed_tokens,
        config.vocab_size,
        config.hidden_size,
    )?;

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for idx in 0..config.num_hidden_layers {
        layers.push(plan_qwen3_layer(
            &mut builder,
            &repo,
            &config,
            dims,
            idx,
            linear_bits,
            qcfg.group_size,
        )?);
    }

    let final_norm =
        plan_f16_norm_exact(&mut builder, &repo, "model.norm.weight", config.hidden_size)?;
    let lm_head = if repo.contains("lm_head.weight") && repo.contains("lm_head.scales") {
        let lm_bits = infer_quant_bits(&repo, "lm_head", embed_group).unwrap_or(embed_bits);
        let proj = plan_quant_linear(
            &mut builder,
            &repo,
            &["lm_head".to_owned()],
            lm_bits,
            embed_group,
        )?;
        require_quant_dims("lm_head", &proj, config.vocab_size, config.hidden_size)?;
        Some(proj)
    } else {
        None
    };

    let (weight_arena, weight_bytes) = if tensa_core::SharedArenaCache::is_enabled()
        && dev.memory_telemetry().is_some_and(|t| t.unified_memory)
    {
        let cache = tensa_core::SharedArenaCache::default();
        let key = repo.cache_fingerprint(&format!(
            "qwen3_b{}_eb{}_g{}",
            linear_bits, embed_bits, qcfg.group_size
        ));
        let (buf, bytes, _res) = builder.build_shared(dev, Some(&repo), &cache, &key)?;
        (buf, bytes)
    } else {
        builder.build(dev, Some(&repo))?
    };
    Ok(LoadedQwen3Weights {
        config,
        weight_arena,
        embed_tokens,
        lm_head,
        layers,
        final_norm,
        weight_bytes,
    })
}
