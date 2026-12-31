//! Multi-format weight structures for `tensa-mla-lm` (`clade:RFC-176`, `clade:DES-604`).
//!
//! Uses [`tensa_model_kit::ModelWeightLoader::open_auto`] to load DeepSeek-V2-Lite,
//! Moonlight-16B-A3B, and DeepSeek-V3 / R1 checkpoints across:
//! - SafeTensors dense BF16 / F16 / F32 and MLX affine quantized weights (`SharedLinearWeight`),
//! - SafeTensors 2D `BlockFp8 (128x128)` weights (`BlockFp8Weight`),
//! - GGUF `deepseek2.*` checkpoints with native packed 2D linears (`GgufWeight`) and 3D MoE expert
//!   stacks (`GgufMoeWeight`).
#![forbid(unsafe_code)]

mod loader;

use std::{fmt, path::Path, sync::Arc};

use tensa_core::{Backend, BlockFp8Weight, DeviceBuffer};
use tensa_model_kit::{ModelWeightLoader, WeightSource};
use tensa_ops::{GgufMoeWeight, GgufWeight, SharedLinearWeight};

use crate::{
    config::MlaLmConfig,
    error::{MlaLmError, Result},
    ops::MlaLmOps,
};

/// Unified 2D linear projection weight `[out_dim, in_dim]` across dense BF16/MLX/Marlin,
/// 2D `BlockFp8 (128x128)`, and native packed GGUF formats.
pub enum MlaLinear<B: Backend> {
    /// Dense BF16, MLX affine Q4/Q8, or CUDA SM80+ Marlin weight.
    Dense(SharedLinearWeight<B>),
    /// 2D block-scaled `F8E4M3` weight with FP32 `scale_inv` grid.
    BlockFp8(BlockFp8Weight<B>),
    /// Native packed GGUF quantized weight (`Q8_0`, `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
    /// `IQ4_NL`, `IQ4_XS`).
    Gguf(GgufWeight<B>),
}

impl<B: Backend> fmt::Debug for MlaLinear<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dense(w) => f.debug_tuple("MlaLinear::Dense").field(w).finish(),
            Self::BlockFp8(w) => f.debug_tuple("MlaLinear::BlockFp8").field(w).finish(),
            Self::Gguf(w) => f.debug_tuple("MlaLinear::Gguf").field(w).finish(),
        }
    }
}

impl<B: Backend> MlaLinear<B> {
    /// Logical `(out_dim, in_dim)` matrix shape.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        match self {
            Self::Dense(w) => w.dims(),
            Self::BlockFp8(w) => (w.out_dim as usize, w.in_dim as usize),
            Self::Gguf(w) => (w.out_dim as usize, w.in_dim as usize),
        }
    }

    /// Device memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Dense(w) => w.memory_bytes(),
            Self::BlockFp8(w) => w.memory_bytes(),
            Self::Gguf(w) => w.memory_bytes(),
        }
    }

    /// Borrows the raw dense BF16 device buffer when stored as unquantized BF16.
    #[must_use]
    pub const fn as_bf16_buffer(&self) -> Option<&B::Buffer> {
        match self {
            Self::Dense(w) => w.as_bf16(),
            Self::BlockFp8(_) | Self::Gguf(_) => None,
        }
    }

    /// Encodes `out[m, out_dim] = x[m, in_dim] @ W^T` in BF16 across all supported storage
    /// formats.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors or returns [`MlaLmError::Unsupported`] if quantized
    /// MLX/Marlin weights are dispatched on a backend without [`tensa_ops::SharedQuantOps`].
    pub fn encode_matmul(
        &self,
        ops: &MlaLmOps<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        out: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        match self {
            Self::Dense(SharedLinearWeight::Bf16 {
                buf,
                out_dim,
                in_dim,
            }) => {
                ops.bf16.linear_bf16(
                    batch,
                    x,
                    buf.view(),
                    None,
                    out,
                    m,
                    *in_dim,
                    *out_dim,
                    true,
                )?;
                Ok(())
            }
            Self::Dense(w) => {
                let Some(ref quant) = ops.quant else {
                    return Err(MlaLmError::Unsupported(
                        "MLX/Marlin quantized SharedLinearWeight requires GPU SharedQuantOps"
                            .to_owned(),
                    ));
                };
                w.linear_bf16_with(batch, quant, x, out, m, |b, xv, wv, yv, rows, k, n| {
                    ops.bf16.linear_bf16(b, xv, wv, None, yv, rows, k, n, true)
                })?;
                Ok(())
            }
            Self::BlockFp8(w) => {
                ops.gguf
                    .linear_block_fp8_bf16(batch, x, w.as_view(), out, m)?;
                Ok(())
            }
            Self::Gguf(w) => {
                ops.gguf.linear_gguf_bf16(batch, x, w.as_view(), out, m)?;
                Ok(())
            }
        }
    }
}

/// Token embedding table stored either as dense BF16 or native packed GGUF blocks.
pub enum MlaEmbedding<B: Backend> {
    /// Dense BF16 embedding table `[vocab_size, hidden_size]`.
    Bf16 {
        /// Device buffer containing `vocab_size * hidden_size` BF16 values.
        buf: B::Buffer,
        /// Vocabulary size.
        vocab_size: usize,
        /// Embedding width (`hidden_size`).
        hidden_size: usize,
    },
    /// Native packed GGUF embedding table `[vocab_size, hidden_size]`.
    Gguf(GgufWeight<B>),
}

impl<B: Backend> fmt::Debug for MlaEmbedding<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bf16 {
                vocab_size,
                hidden_size,
                ..
            } => f
                .debug_struct("MlaEmbedding::Bf16")
                .field("vocab_size", vocab_size)
                .field("hidden_size", hidden_size)
                .finish_non_exhaustive(),
            Self::Gguf(w) => f.debug_tuple("MlaEmbedding::Gguf").field(w).finish(),
        }
    }
}

impl<B: Backend> MlaEmbedding<B> {
    /// Device memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 { buf, .. } => buf.len_bytes(),
            Self::Gguf(w) => w.memory_bytes(),
        }
    }

    /// Encodes BF16 token embedding lookup `out[num_tokens, hidden_size]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn encode_lookup(
        &self,
        ops: &MlaLmOps<B>,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        out: B::View<'_>,
        num_tokens: usize,
    ) -> Result<()> {
        match self {
            Self::Bf16 {
                buf,
                vocab_size,
                hidden_size,
            } => {
                ops.bf16.embed_lookup_bf16(
                    batch,
                    token_ids,
                    buf.view(),
                    out,
                    num_tokens,
                    *hidden_size,
                    *vocab_size,
                    1.0,
                )?;
                Ok(())
            }
            Self::Gguf(w) => {
                ops.gguf
                    .embed_lookup_gguf_bf16(batch, token_ids, w.as_view(), out, num_tokens)?;
                Ok(())
            }
        }
    }

    /// Projects `x[m, hidden_size]` through the tied embedding table to produce
    /// `logits[m, vocab_size]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn encode_tied_lm_head(
        &self,
        ops: &MlaLmOps<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        out: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        match self {
            Self::Bf16 {
                buf,
                vocab_size,
                hidden_size,
            } => {
                ops.bf16.linear_bf16(
                    batch,
                    x,
                    buf.view(),
                    None,
                    out,
                    m,
                    *hidden_size,
                    *vocab_size,
                    true,
                )?;
                Ok(())
            }
            Self::Gguf(w) => {
                ops.gguf.linear_gguf_bf16(batch, x, w.as_view(), out, m)?;
                Ok(())
            }
        }
    }
}

/// Query projection path for MLA attention.
#[derive(Debug)]
pub enum MlaQueryWeights<B: Backend> {
    /// Direct query projection `q_proj` (`q_lora_rank = None`, DeepSeek-V2-Lite / Moonlight).
    Direct(MlaLinear<B>),
    /// Low-rank compressed query projection (`q_lora_rank = Some(..)`, DeepSeek-V3 / R1).
    Compressed {
        /// Down-projection `[q_lora_rank, hidden_size]`.
        q_a_proj: MlaLinear<B>,
        /// RMSNorm weight `[q_lora_rank]` (BF16).
        q_a_layernorm: B::Buffer,
        /// Up-projection `[num_heads * (qk_nope_head_dim + qk_rope_head_dim), q_lora_rank]`.
        q_b_proj: MlaLinear<B>,
    },
}

impl<B: Backend> MlaQueryWeights<B> {
    /// Device memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Direct(q) => q.memory_bytes(),
            Self::Compressed {
                q_a_proj,
                q_a_layernorm,
                q_b_proj,
            } => q_a_proj.memory_bytes() + q_a_layernorm.len_bytes() + q_b_proj.memory_bytes(),
        }
    }
}

/// Multi-Head Latent Attention (MLA) weights for one decoder layer, with pre-split absorbed
/// `W_UK` and `W_UV` per-head tensors for [`tensa_ops::SharedMlaOps`].
#[derive(Debug)]
pub struct MlaAttentionWeights<B: Backend> {
    /// Direct or low-rank compressed query projection weights.
    pub query: MlaQueryWeights<B>,
    /// Compressed KV + shared RoPE key projection `[kv_lora_rank + qk_rope_head_dim,
    /// hidden_size]`.
    pub kv_a_proj_with_mqa: MlaLinear<B>,
    /// Latent KV RMSNorm weight `[kv_lora_rank]` (BF16).
    pub kv_a_layernorm: B::Buffer,
    /// Absorbed per-head K-nope weight `W_UK` `[num_heads, kv_lora_rank, qk_nope_head_dim]`
    /// (BF16).
    pub w_uk: B::Buffer,
    /// Absorbed per-head V weight `W_UV` `[num_heads, v_head_dim, kv_lora_rank]` (BF16).
    pub w_uv: B::Buffer,
    /// Output projection `[hidden_size, num_heads * v_head_dim]`.
    pub o_proj: MlaLinear<B>,
}

impl<B: Backend> MlaAttentionWeights<B> {
    /// Device memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.query.memory_bytes()
            + self.kv_a_proj_with_mqa.memory_bytes()
            + self.kv_a_layernorm.len_bytes()
            + self.w_uk.len_bytes()
            + self.w_uv.len_bytes()
            + self.o_proj.memory_bytes()
    }
}

/// Standard SwiGLU feed-forward triplet (`gate_proj`, `up_proj`, `down_proj`).
#[derive(Debug)]
pub struct DenseSwiGlu<B: Backend> {
    /// Gate projection `[inter_dim, hidden_size]`.
    pub gate_proj: MlaLinear<B>,
    /// Up projection `[inter_dim, hidden_size]`.
    pub up_proj: MlaLinear<B>,
    /// Down projection `[hidden_size, inter_dim]`.
    pub down_proj: MlaLinear<B>,
}

impl<B: Backend> DenseSwiGlu<B> {
    /// Device memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.gate_proj.memory_bytes() + self.up_proj.memory_bytes() + self.down_proj.memory_bytes()
    }
}

/// Routed expert weight bank supporting stacked BF16, native 3D GGUF, and per-expert `BlockFp8`
/// / mixed formats.
pub enum MlaRoutedExperts<B: Backend> {
    /// Stacked 3D BF16 expert banks (`[E, I, D]`, `[E, I, D]`, `[E, D, I]`) dispatched zero-sync
    /// via [`tensa_ops::SharedSwiGluMoeOps::forward_bf16`].
    StackedBf16 {
        /// Stacked gate weights `[E, moe_intermediate_size, hidden_size]` (BF16).
        w_gate: B::Buffer,
        /// Stacked up weights `[E, moe_intermediate_size, hidden_size]` (BF16).
        w_up: B::Buffer,
        /// Stacked down weights `[E, hidden_size, moe_intermediate_size]` (BF16).
        w_down: B::Buffer,
    },
    /// Native packed 3D GGUF expert stacks dispatched zero-sync via
    /// [`tensa_ops::SharedGgufMoeOps`].
    Gguf3d {
        /// 3D GGUF gate stack `[E, moe_intermediate_size, hidden_size]`.
        w_gate: GgufMoeWeight<B>,
        /// 3D GGUF up stack `[E, moe_intermediate_size, hidden_size]`.
        w_up: GgufMoeWeight<B>,
        /// 3D GGUF down stack `[E, hidden_size, moe_intermediate_size]`.
        w_down: GgufMoeWeight<B>,
    },
    /// Per-expert linear triplets (used for 2D `BlockFp8 (128x128)` or heterogeneous per-expert
    /// weights without host dequantization).
    PerExpert(Vec<DenseSwiGlu<B>>),
}

impl<B: Backend> fmt::Debug for MlaRoutedExperts<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StackedBf16 {
                w_gate,
                w_up,
                w_down,
            } => f
                .debug_struct("MlaRoutedExperts::StackedBf16")
                .field(
                    "bytes",
                    &(w_gate.len_bytes() + w_up.len_bytes() + w_down.len_bytes()),
                )
                .finish(),
            Self::Gguf3d {
                w_gate,
                w_up,
                w_down,
            } => f
                .debug_struct("MlaRoutedExperts::Gguf3d")
                .field("w_gate", w_gate)
                .field("w_up", w_up)
                .field("w_down", w_down)
                .finish(),
            Self::PerExpert(exps) => f
                .debug_struct("MlaRoutedExperts::PerExpert")
                .field("num_experts", &exps.len())
                .finish(),
        }
    }
}

impl<B: Backend> MlaRoutedExperts<B> {
    /// Device memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::StackedBf16 {
                w_gate,
                w_up,
                w_down,
            } => w_gate.len_bytes() + w_up.len_bytes() + w_down.len_bytes(),
            Self::Gguf3d {
                w_gate,
                w_up,
                w_down,
            } => w_gate.memory_bytes() + w_up.memory_bytes() + w_down.memory_bytes(),
            Self::PerExpert(exps) => exps.iter().map(DenseSwiGlu::memory_bytes).sum(),
        }
    }
}

/// Layer FFN weights: either dense SwiGLU or DeepSeekMoE (router + routed experts + optional
/// shared expert).
#[derive(Debug)]
pub enum MlaMlpWeights<B: Backend> {
    /// Dense SwiGLU FFN (used by layers `< first_k_dense_replace` or non-MoE layers).
    Dense(DenseSwiGlu<B>),
    /// DeepSeekMoE FFN with top-k router, optional auxiliary-loss-free bias, routed experts, and
    /// optional always-active shared expert.
    Moe {
        /// Router gate projection `[n_routed_experts, hidden_size]`.
        router_weight: MlaLinear<B>,
        /// Optional FP32 `e_score_correction_bias` `[n_routed_experts]` (DeepSeek-V3 / R1).
        e_score_correction_bias: Option<B::Buffer>,
        /// Routed expert weight bank.
        routed: MlaRoutedExperts<B>,
        /// Optional always-active shared expert FFN.
        shared: Option<DenseSwiGlu<B>>,
    },
}

impl<B: Backend> MlaMlpWeights<B> {
    /// Device memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Dense(d) => d.memory_bytes(),
            Self::Moe {
                router_weight,
                e_score_correction_bias,
                routed,
                shared,
            } => {
                router_weight.memory_bytes()
                    + e_score_correction_bias
                        .as_ref()
                        .map_or(0, DeviceBuffer::len_bytes)
                    + routed.memory_bytes()
                    + shared.as_ref().map_or(0, DenseSwiGlu::memory_bytes)
            }
        }
    }
}

/// Complete weights for one MLA + Dense/MoE decoder layer.
#[derive(Debug)]
pub struct MlaLayerWeights<B: Backend> {
    /// Pre-attention RMSNorm weight `[hidden_size]` (BF16).
    pub input_layernorm: B::Buffer,
    /// Multi-Head Latent Attention weights.
    pub attn: MlaAttentionWeights<B>,
    /// Post-attention RMSNorm weight `[hidden_size]` (BF16).
    pub post_attention_layernorm: B::Buffer,
    /// Dense SwiGLU or DeepSeekMoE FFN weights.
    pub mlp: MlaMlpWeights<B>,
}

impl<B: Backend> MlaLayerWeights<B> {
    /// Device memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.input_layernorm.len_bytes()
            + self.attn.memory_bytes()
            + self.post_attention_layernorm.len_bytes()
            + self.mlp.memory_bytes()
    }
}

/// Complete device-resident weights for an MLA + DeepSeekMoE language model.
#[derive(Debug)]
pub struct MlaLmWeights<B: Backend> {
    /// Validated model architecture configuration.
    pub config: MlaLmConfig,
    /// Token embedding table (`[vocab_size, hidden_size]`).
    pub embed_tokens: MlaEmbedding<B>,
    /// Decoder layers in execution order (`0..config.num_hidden_layers`).
    pub layers: Vec<MlaLayerWeights<B>>,
    /// Final RMSNorm weight `[hidden_size]` (BF16).
    pub final_norm: B::Buffer,
    /// Optional untied LM head projection (`None` when tied to `embed_tokens`).
    pub lm_head: Option<MlaLinear<B>>,
}

impl<B: Backend> MlaLmWeights<B> {
    /// Total device bytes allocated across embeddings, layers, final norm, and LM head.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.embed_tokens.memory_bytes()
            + self
                .layers
                .iter()
                .map(MlaLayerWeights::memory_bytes)
                .sum::<usize>()
            + self.final_norm.len_bytes()
            + self.lm_head.as_ref().map_or(0, MlaLinear::memory_bytes)
    }

    /// Auto-detects SafeTensors (BF16 / 2D Block-FP8) vs GGUF `deepseek2` checkpoint at `path`,
    /// parses [`MlaLmConfig`], and loads all weights onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`MlaLmError`] on missing files, invalid config, shape/dtype mismatch, or GPU
    /// upload failure.
    pub fn load_auto(dev: Arc<B>, path: &Path) -> Result<Self> {
        let loader = ModelWeightLoader::open_auto(dev, path)?;
        let cfg = match loader.source() {
            WeightSource::Gguf(repo) => MlaLmConfig::from_gguf(repo)?,
            WeightSource::Safetensors(_) => {
                let dir = if path.is_file() {
                    path.parent().unwrap_or(path)
                } else {
                    path
                };
                MlaLmConfig::from_dir(dir)?
            }
            _ => {
                return Err(MlaLmError::Unsupported(
                    "unrecognized WeightSource variant".to_owned(),
                ));
            }
        };
        Self::load_from_loader(&loader, cfg)
    }

    /// Loads all weights from an already-opened [`ModelWeightLoader<B>`] matching `config`.
    ///
    /// # Errors
    ///
    /// Returns [`MlaLmError`] on invalid config, missing tensors, shape mismatch, or upload error.
    pub fn load_from_loader(loader: &ModelWeightLoader<B>, config: MlaLmConfig) -> Result<Self> {
        config.validate()?;
        match loader.source() {
            WeightSource::Safetensors(repo) => {
                loader::load_safetensors_weights(loader, repo, config)
            }
            WeightSource::Gguf(repo) => loader::load_gguf_weights(loader, repo, config),
            _ => Err(MlaLmError::Unsupported(
                "unrecognized WeightSource variant".to_owned(),
            )),
        }
    }
}

/// Splits a raw BF16 `kv_b_proj` matrix `[H * (qk_nope_head_dim + v_head_dim), kv_lora_rank]`
/// into per-head absorbed projections:
/// - `w_uk`: `[H, kv_lora_rank, qk_nope_head_dim]` (BF16)
/// - `w_uv`: `[H, v_head_dim, kv_lora_rank]` (BF16)
///
/// # Errors
///
/// Returns [`MlaLmError::InvalidInput`] on byte-length mismatch or integer overflow, or
/// propagates device upload errors.
pub fn split_kv_b_proj_bf16<B: Backend>(
    dev: &B,
    kv_b_bf16: &[u8],
    num_heads: usize,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
) -> Result<(B::Buffer, B::Buffer)> {
    let rows_per_head = qk_nope_head_dim
        .checked_add(v_head_dim)
        .ok_or_else(|| MlaLmError::InvalidInput("qk_nope + v_head_dim overflow".to_owned()))?;
    let expected = num_heads
        .checked_mul(rows_per_head)
        .and_then(|v| v.checked_mul(kv_lora_rank))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| MlaLmError::InvalidInput("kv_b_proj byte size overflow".to_owned()))?;
    if kv_b_bf16.len() != expected {
        return Err(MlaLmError::InvalidInput(format!(
            "kv_b_proj BF16 byte length {} != expected {expected}",
            kv_b_bf16.len()
        )));
    }

    let uk_bytes = num_heads
        .checked_mul(kv_lora_rank)
        .and_then(|v| v.checked_mul(qk_nope_head_dim))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| MlaLmError::InvalidInput("w_uk byte size overflow".to_owned()))?;
    let uv_bytes = num_heads
        .checked_mul(v_head_dim)
        .and_then(|v| v.checked_mul(kv_lora_rank))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| MlaLmError::InvalidInput("w_uv byte size overflow".to_owned()))?;

    let mut uk_all = vec![0_u8; uk_bytes];
    let mut uv_all = Vec::with_capacity(uv_bytes);
    for hi in 0..num_heads {
        let uk_head_base = hi * kv_lora_rank * qk_nope_head_dim * 2;
        for r in 0..qk_nope_head_dim {
            let src_row = (hi * rows_per_head + r) * kv_lora_rank;
            for c in 0..kv_lora_rank {
                let src = (src_row + c) * 2;
                let dst = uk_head_base + (c * qk_nope_head_dim + r) * 2;
                uk_all[dst] = kv_b_bf16[src];
                uk_all[dst + 1] = kv_b_bf16[src + 1];
            }
        }
        let uv_start = (hi * rows_per_head + qk_nope_head_dim) * kv_lora_rank * 2;
        let uv_end = uv_start + v_head_dim * kv_lora_rank * 2;
        uv_all.extend_from_slice(&kv_b_bf16[uv_start..uv_end]);
    }

    Ok((
        dev.device_buffer_from_slice(&uk_all)?,
        dev.device_buffer_from_slice(&uv_all)?,
    ))
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use half::bf16;

    use super::*;

    #[cfg(feature = "cpu")]
    #[test]
    fn split_kv_b_proj_transposes_uk_and_slices_uv_exact() {
        let dev = tensa_cpu::CpuContext::new();
        let (h, dn, dv, dk) = (2_usize, 3_usize, 4_usize, 5_usize);
        let rows_per_head = dn + dv;
        let mut raw = Vec::with_capacity(h * rows_per_head * dk * 2);
        for hi in 0..h {
            for r in 0..rows_per_head {
                for c in 0..dk {
                    let v = (hi * 100 + r * 10 + c) as f32;
                    raw.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
        }
        let (w_uk, w_uv) = split_kv_b_proj_bf16(&dev, &raw, h, dn, dv, dk).expect("split");
        let mut uk_bytes = vec![0_u8; h * dk * dn * 2];
        let mut uv_bytes = vec![0_u8; h * dv * dk * 2];
        dev.read_device_bytes_at(&w_uk, 0, &mut uk_bytes)
            .expect("read uk");
        dev.read_device_bytes_at(&w_uv, 0, &mut uv_bytes)
            .expect("read uv");

        for hi in 0..h {
            for c in 0..dk {
                for r in 0..dn {
                    let idx = ((hi * dk + c) * dn + r) * 2;
                    let got = bf16::from_le_bytes([uk_bytes[idx], uk_bytes[idx + 1]]).to_f32();
                    let expected = (hi * 100 + r * 10 + c) as f32;
                    assert!((got - expected).abs() < 1e-3);
                }
            }
            for r in 0..dv {
                for c in 0..dk {
                    let idx = ((hi * dv + r) * dk + c) * 2;
                    let got = bf16::from_le_bytes([uv_bytes[idx], uv_bytes[idx + 1]]).to_f32();
                    let expected = (hi * 100 + (dn + r) * 10 + c) as f32;
                    assert!((got - expected).abs() < 1e-3);
                }
            }
        }
    }
}
