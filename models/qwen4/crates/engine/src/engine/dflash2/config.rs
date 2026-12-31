use std::path::Path;

use serde_json::Value;
use tensa_qwen4_backend::{
    Backend, DFlashGemmParams, DeviceBuffer, MxfpWeight, QuantWeight, Qwen4Kernels,
};

use super::DFLASH2_MAX_BLOCK;
use crate::engine::{
    config::TextConfig,
    error::{EngineError, Result},
};

/// On-load weight storage format for DFlash2 draft linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DFlash2WeightFormat {
    /// Native BF16 draft projections (exact reference precision).
    Bf16,
    /// OCP MXFP4 (`FP4 E2M1 + UE8M0` group-32 scales, Metal 4.1 hardware NAX + portable `q512`).
    #[default]
    Mxfp4,
    /// 4-bit group-64 MLX affine quantized draft projections (`qmv_or_qmm`).
    Q4Affine,
    /// 8-bit group-64 MLX affine quantized draft projections (`qmv_or_qmm`).
    Q8Affine,
}

impl DFlash2WeightFormat {
    /// Parses a user/env string (`bf16` | `mxfp4` | `q4` | `q8`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "native" => Some(Self::Bf16),
            "mxfp4" | "fp4" => Some(Self::Mxfp4),
            "q4" | "int4" | "4" | "q4-affine" => Some(Self::Q4Affine),
            "q8" | "int8" | "8" | "q8-affine" => Some(Self::Q8Affine),
            _ => None,
        }
    }

    /// Reads optional `TENSA_DFLASH2_FORMAT` override (defaults to [`Self::Mxfp4`]).
    #[must_use]
    pub fn from_env() -> Self {
        std::env::var("TENSA_DFLASH2_FORMAT")
            .ok()
            .and_then(|s| Self::parse(&s))
            .unwrap_or(Self::Mxfp4)
    }
}

/// Parsed DFlash2 `config.json` hyperparameters validated against the target [`TextConfig`].
#[derive(Debug, Clone)]
pub struct DFlash2Config {
    /// Hidden width (`2048` for Qwen4-35B-A3B).
    pub hidden_size: u32,
    /// Draft MLP intermediate width.
    pub intermediate_size: u32,
    /// Number of DFlash2 transformer layers (typically `5`).
    pub num_layers: u32,
    /// Query attention head count.
    pub num_attention_heads: u32,
    /// Key/value attention head count.
    pub num_key_value_heads: u32,
    /// Per-head dimension (`<= 128`).
    pub head_dim: u32,
    /// Shared target vocabulary size.
    pub vocab_size: usize,
    /// Draft block length (`2..=8`; proposes up to `block_size - 1` tokens per step).
    pub block_size: u32,
    /// Sliding-window KV length (`ring_cap = window.max(16)`).
    pub sliding_window: u32,
    /// Grouped dynamic convolution kernel width (`ks`).
    pub conv_kernel_size: u32,
    /// Channels per dynamic convolution group.
    pub conv_group_size: u32,
    /// Candidate selector bilinear codebook rank.
    pub selector_rank: u32,
    /// Candidate selector Top-K pool per position (`1..=16`).
    pub selector_top_k: u32,
    /// Mask token ID filling positions `1..block_size`.
    pub mask_token_id: u32,
    /// Whether intra-block attention is causal (`false` = bidirectional DFlash2 default).
    pub is_causal: bool,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// NeoX RoPE base theta.
    pub rope_theta: f32,
    /// Target model layer indices whose post-layer mixed hidden states feed DFlash2 `fc`.
    pub target_layer_ids: Vec<usize>,
}

impl DFlash2Config {
    /// Loads and validates `draft_dir/config.json` against `target`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] on missing/invalid fields or target mismatch.
    #[allow(clippy::disallowed_methods)]
    pub fn from_dir(draft_dir: &Path, target: &TextConfig) -> Result<Self> {
        let path = draft_dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| {
            EngineError::InvalidConfig(format!("failed to read {}: {e}", path.display()))
        })?;
        let cfg: Value = serde_json::from_str(&text)
            .map_err(|e| EngineError::InvalidConfig(format!("invalid DFlash2 config.json: {e}")))?;
        let dflash = cfg
            .get("dflash_config")
            .filter(|v| v.is_object())
            .ok_or_else(|| {
                EngineError::InvalidConfig("DFlash2 config.json missing dflash_config".to_owned())
            })?;

        let req_u32 = |v: &Value, key: &str| -> Result<u32> {
            v.get(key)
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    EngineError::InvalidConfig(format!("DFlash2 missing or invalid {key}"))
                })
        };

        let hidden_size = req_u32(&cfg, "hidden_size")?;
        let intermediate_size = req_u32(&cfg, "intermediate_size")?;
        let num_layers = req_u32(&cfg, "num_hidden_layers")?;
        let num_attention_heads = req_u32(&cfg, "num_attention_heads")?;
        let num_key_value_heads = req_u32(&cfg, "num_key_value_heads")?;
        let head_dim = req_u32(&cfg, "head_dim")?;
        let vocab_size = req_u32(&cfg, "vocab_size")? as usize;
        let block_size = dflash
            .get("block_size")
            .or_else(|| cfg.get("block_size"))
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| (2..=(DFLASH2_MAX_BLOCK as u32)).contains(&n))
            .ok_or_else(|| {
                EngineError::InvalidConfig("DFlash2 block_size must be in 2..=8".to_owned())
            })?;
        let sliding_window = cfg
            .get("sliding_window")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(2048)
            .max(16);
        let conv_kernel_size = req_u32(dflash, "conv_kernel_size")?;
        let conv_group_size = req_u32(dflash, "conv_group_size")?;
        let selector_rank = req_u32(dflash, "selector_rank")?;
        let selector_top_k = req_u32(dflash, "selector_top_k")?;
        let mask_token_id = dflash
            .get("mask_token_id")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&id| (id as usize) < vocab_size)
            .ok_or_else(|| {
                EngineError::InvalidConfig("invalid DFlash2 mask_token_id".to_owned())
            })?;
        let is_causal = cfg
            .get("is_causal")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let rms_norm_eps = cfg
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let rope_theta = cfg
            .get("rope_theta")
            .and_then(Value::as_f64)
            .unwrap_or(10_000_000.0) as f32;

        let target_layer_ids: Vec<usize> = dflash
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                EngineError::InvalidConfig("DFlash2 missing target_layer_ids".to_owned())
            })?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        EngineError::InvalidConfig("invalid DFlash2 target_layer_id".to_owned())
                    })
            })
            .collect::<Result<Vec<_>>>()?;

        if target_layer_ids.is_empty() {
            return Err(EngineError::InvalidConfig(
                "DFlash2 target_layer_ids cannot be empty".to_owned(),
            ));
        }
        if hidden_size != target.hidden_size || vocab_size != target.vocab_size as usize {
            return Err(EngineError::InvalidConfig(format!(
                "DFlash2 mismatch with target: hidden {hidden_size} vs {}, vocab {vocab_size} vs \
                 {}",
                target.hidden_size, target.vocab_size
            )));
        }
        if target_layer_ids
            .iter()
            .any(|&id| id >= target.num_hidden_layers)
        {
            return Err(EngineError::InvalidConfig(
                "DFlash2 target_layer_ids exceed target num_hidden_layers".to_owned(),
            ));
        }
        if head_dim > 128
            || !num_attention_heads.is_multiple_of(num_key_value_heads)
            || !hidden_size.is_multiple_of(conv_group_size)
            || selector_top_k > 16
        {
            return Err(EngineError::InvalidConfig(
                "unsupported DFlash2 head/conv/selector dimensions".to_owned(),
            ));
        }

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            block_size,
            sliding_window,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            mask_token_id,
            is_causal,
            rms_norm_eps,
            rope_theta,
            target_layer_ids,
        })
    }

    /// Concatenated target feature width (`target_layer_ids.len() * hidden_size`).
    #[must_use]
    pub fn concat_dim(&self) -> u32 {
        (self.target_layer_ids.len() as u32).saturating_mul(self.hidden_size)
    }

    /// Dynamic convolution kernel projection output rows (`2 * ks * (hidden / group)`).
    #[must_use]
    pub const fn dyn_dim(&self) -> u32 {
        2 * self.conv_kernel_size * (self.hidden_size / self.conv_group_size)
    }

    /// Maximum draft tokens proposed per step (`block_size - 1`).
    #[must_use]
    pub const fn max_drafts(&self) -> usize {
        self.block_size.saturating_sub(1) as usize
    }
}

/// Cumulative runtime telemetry for [`DFlash2Model`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DFlash2Stats {
    /// Total draft proposals executed.
    pub calls: usize,
    /// Total target feature rows ingested into DFlash2 KV rings.
    pub ingest_tokens: usize,
    /// Total draft tokens proposed across all calls.
    pub drafted_tokens: usize,
    /// Total wall time spent inside `propose` in milliseconds.
    pub total_ms: f64,
    /// Total GPU weight bytes resident for the draft transformer.
    pub weight_bytes: usize,
}

/// Draft linear weight stored in native BF16, OCP MXFP4, or affine Q4/Q8.
#[derive(Debug)]
pub(super) enum DraftLinear<B: Backend> {
    Bf16 { w: B::Buffer, rows: u32, cols: u32 },
    Mxfp(MxfpWeight<B>),
    Affine(QuantWeight<B>),
}

impl<B: Backend> DraftLinear<B> {
    pub(super) fn len_bytes(&self) -> usize {
        match self {
            Self::Bf16 { w, .. } => w.len_bytes(),
            Self::Mxfp(m) => m.total_bytes(),
            Self::Affine(q) => q.w_q.len_bytes() + q.scales.len_bytes() + q.biases.len_bytes(),
        }
    }

    pub(super) fn push_buffers<'a>(&'a self, v: &mut Vec<&'a B::Buffer>) {
        match self {
            Self::Bf16 { w, .. } => v.push(w),
            Self::Mxfp(m) => {
                v.push(&m.w_q);
                v.push(&m.scales);
            }
            Self::Affine(q) => {
                v.push(&q.w_q);
                v.push(&q.scales);
                v.push(&q.biases);
            }
        }
    }

    /// Encodes `y_bf16 [m, rows] = x_bf16 [m, cols] @ W^T` directly in BF16 (`clade:DES-474`
    /// Phase 1), eliminating all intermediate `bf16_to_f32` conversions and barriers.
    pub(super) fn encode_bf16(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        match self {
            Self::Bf16 { w, rows, cols } => pipes.dflash_bf16_gemm(
                batch,
                x_bf16,
                w.view(),
                y_bf16,
                y_bf16,
                DFlashGemmParams {
                    m,
                    n: *rows,
                    k: *cols,
                    x_is_bf16: 1,
                    out_is_bf16: 2,
                    pad0: 0,
                },
            )?,
            Self::Mxfp(mx) => pipes.mxfp_matmul(batch, x_bf16, mx.as_view(), y_bf16, m)?,
            Self::Affine(q) => pipes.qmv_or_qmm(batch, x_bf16, q.as_view(), y_bf16, m)?,
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct DFlash2Layer<B: Backend> {
    pub(super) input_norm: B::Buffer,
    pub(super) post_norm: B::Buffer,
    pub(super) attn_base: B::Buffer,
    pub(super) attn_kproj: DraftLinear<B>,
    pub(super) mlp_base: B::Buffer,
    pub(super) mlp_kproj: DraftLinear<B>,
    pub(super) q_proj: DraftLinear<B>,
    pub(super) k_proj: DraftLinear<B>,
    pub(super) v_proj: DraftLinear<B>,
    pub(super) o_proj: DraftLinear<B>,
    pub(super) q_norm: B::Buffer,
    pub(super) k_norm: B::Buffer,
    pub(super) gate_proj: DraftLinear<B>,
    pub(super) up_proj: DraftLinear<B>,
    pub(super) down_proj: DraftLinear<B>,
}

#[derive(Debug)]
pub(super) enum CodebookStorage<B: Backend> {
    /// Symmetric per-row INT8 GPU codebook (`~2x` smaller than host BF16 RAM) enabling zero-sync
    /// GPU `dflash_selector_walk_i8` fused directly into the target verification command list.
    GpuInt8 { q: B::Buffer, scales: B::Buffer },
    /// Host RAM BF16 codebook (`TENSA_DFLASH2_CODEBOOK_RAM_BF16=1`, reference precision).
    Ram { bytes: Vec<u8>, row_bytes: usize },
    /// Disk-backed `pread` codebook (enabled via `TENSA_DFLASH2_CODEBOOK_DISK=1`).
    Disk(DiskCodebook),
}

impl<B: Backend> CodebookStorage<B> {
    pub(super) fn len_bytes(&self) -> usize {
        match self {
            Self::GpuInt8 { q, scales } => q.len_bytes() + scales.len_bytes(),
            Self::Ram { .. } | Self::Disk(_) => 0,
        }
    }

    pub(super) fn push_buffers<'a>(&'a self, v: &mut Vec<&'a B::Buffer>) {
        if let Self::GpuInt8 { q, scales } = self {
            v.push(q);
            v.push(scales);
        }
    }
}

#[derive(Debug)]
pub(super) enum DFlash2KvRing<B: Backend> {
    /// Default RING8 symmetric INT8 KV ring + per-(pos, head) FP32 scales (50% KV bandwidth).
    Ring8 {
        kv_i8: Vec<B::Buffer>,
        scales: Vec<B::Buffer>,
    },
    /// Legacy BF16 KV ring (opt-in via `TENSA_DFLASH2_RING=bf16`).
    Bf16(Vec<B::Buffer>),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DiskCodebook {
    pub(super) shard_idx: usize,
    pub(super) file_offset: u64,
    pub(super) row_bytes: usize,
}
