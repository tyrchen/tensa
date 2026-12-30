//! VRAM-adaptive activation checkpointing policies and per-layer saved activation caches shared
//! between [`crate::lora::CausalLoraTrainer`] and [`crate::full::CausalFullTrainer`].
#![forbid(unsafe_code)]

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, DeviceBuffer, Placement};

use crate::{
    config::CausalLmConfig,
    decoder::DecoderLayerBuffers,
    error::{LmTrainError, Result},
};

/// Activation checkpointing policy controlling the VRAM vs backward-recomputation tradeoff.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointingMode {
    /// Automatically resolve to `Off`, `Selective`, `EveryK(2)`, or `Full` from available GPU
    /// activation VRAM budget versus estimated per-layer activation footprint.
    #[default]
    Auto,
    /// Store full per-layer activations for every layer (zero backward recomputation).
    Off,
    /// Store attention intermediates (`x_norm`, `q/k/v`, `attn_out`, `lse`, `o_out`, `h_mid`)
    /// per layer and recompute only the MLP block during backward (~60% lower activation VRAM than
    /// `Off` while skipping 100% of O(S^2) SDPA forward recomputation).
    Selective,
    /// Checkpoint every `k`-th layer (`l % k == 0` recomputes; all other layers store full
    /// activations). `EveryK(0)` and `EveryK(1)` behave identically to [`Self::Full`].
    EveryK(usize),
    /// Full per-layer activation checkpointing (store only layer inputs, recompute every layer
    /// in backward — minimal VRAM).
    Full,
}

impl fmt::Display for CheckpointingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Off => f.write_str("off"),
            Self::Selective => f.write_str("selective"),
            Self::EveryK(k) => write!(f, "every:{k}"),
            Self::Full => f.write_str("full"),
        }
    }
}

impl FromStr for CheckpointingMode {
    type Err = LmTrainError;

    fn from_str(s: &str) -> Result<Self> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "" | "auto" => Ok(Self::Auto),
            "off" | "none" | "false" => Ok(Self::Off),
            "selective" | "attn" => Ok(Self::Selective),
            "full" | "all" | "true" => Ok(Self::Full),
            _ => {
                let rest = lower
                    .strip_prefix("every:")
                    .or_else(|| lower.strip_prefix("every_k:"))
                    .or_else(|| lower.strip_prefix("every-k:"))
                    .or_else(|| lower.strip_prefix("everyk:"));
                if let Some(num) = rest {
                    let k = num.parse::<usize>().map_err(|_| {
                        LmTrainError::Config(format!(
                            "invalid checkpointing interval `{s}`: expected `every:<N>` with N >= \
                             1"
                        ))
                    })?;
                    if k == 0 {
                        return Err(LmTrainError::Config(
                            "checkpointing `every:0` is invalid; use `every:K` with K >= 1"
                                .to_owned(),
                        ));
                    }
                    Ok(Self::EveryK(k))
                } else {
                    Err(LmTrainError::Config(format!(
                        "invalid checkpointing mode `{s}` (expected `auto`, `off`, `selective`, \
                         `full`, or `every:<K>`)"
                    )))
                }
            }
        }
    }
}

/// Estimated GPU bytes required to store attention-only intermediates for ONE layer at sequence
/// length `seq_len`.
#[must_use]
pub fn estimate_layer_selective_activation_bytes(cfg: &CausalLmConfig, seq_len: usize) -> usize {
    let s = seq_len.max(1);
    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let h = cfg.num_attention_heads;
    // x_norm (D) + q_raw/q_normed/q_rot (3*q_dim) + k_raw/k_normed/k_rot/v (4*kv_dim)
    // + attn_out (q_dim) + o_out (D) + h_mid (D) in BF16 (2 B) + lse (H) in FP32 (4 B).
    let bf16_elems = (3 * d).saturating_add(4 * q_dim).saturating_add(4 * kv_dim);
    s.saturating_mul(bf16_elems)
        .saturating_mul(2)
        .saturating_add(s.saturating_mul(h).saturating_mul(4))
}

/// Estimated GPU bytes required to store ALL intermediates (attention + MLP) for ONE layer at
/// sequence length `seq_len`.
#[must_use]
pub fn estimate_layer_full_activation_bytes(cfg: &CausalLmConfig, seq_len: usize) -> usize {
    let s = seq_len.max(1);
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    // Selective attn buffers + mlp_norm (D) + gate/up/mlp_act (3*inter) + down_out (D) in BF16.
    let mlp_bytes = s.saturating_mul(2 * d + 3 * inter).saturating_mul(2);
    estimate_layer_selective_activation_bytes(cfg, seq_len).saturating_add(mlp_bytes)
}

impl CheckpointingMode {
    /// Resolves `Auto` against an explicit available activation VRAM budget (in bytes).
    /// Non-`Auto` modes return themselves unchanged (with `EveryK(0 | 1)` normalized to `Full`).
    #[must_use]
    pub fn resolve_for_budget(
        self,
        cfg: &CausalLmConfig,
        seq_len: usize,
        avail_activation_budget_bytes: usize,
    ) -> Self {
        match self {
            Self::Auto => {
                if avail_activation_budget_bytes == 0 {
                    return Self::Full;
                }
                let layers = cfg.num_hidden_layers.max(1);
                let full_total =
                    estimate_layer_full_activation_bytes(cfg, seq_len).saturating_mul(layers);
                if full_total <= avail_activation_budget_bytes {
                    return Self::Off;
                }
                let selective_total =
                    estimate_layer_selective_activation_bytes(cfg, seq_len).saturating_mul(layers);
                if selective_total <= avail_activation_budget_bytes {
                    return Self::Selective;
                }
                if layers >= 2 && (full_total / 2) <= avail_activation_budget_bytes {
                    return Self::EveryK(2);
                }
                Self::Full
            }
            Self::EveryK(0 | 1) => Self::Full,
            other => other,
        }
    }

    /// Resolves `self` against the live backend's remaining VRAM headroom (or `explicit_budget`
    /// when configured).
    #[must_use]
    pub fn resolve_for_device<B: Backend>(
        self,
        dev: &B,
        cfg: &CausalLmConfig,
        seq_len: usize,
        explicit_budget_bytes: Option<usize>,
    ) -> Self {
        if self != Self::Auto {
            return self.resolve_for_budget(cfg, seq_len, 0);
        }
        let budget = explicit_budget_bytes.unwrap_or_else(|| {
            let max_ws = usize::try_from(dev.recommended_max_working_set_bytes()).unwrap_or(0);
            let used = dev.current_allocated_bytes();
            if max_ws > used {
                // Allow up to 40% of remaining free working set for saved layer activations.
                ((max_ws - used) * 40) / 100
            } else {
                0
            }
        });
        self.resolve_for_budget(cfg, seq_len, budget)
    }
}

/// Attention-only saved intermediates for one layer (`Selective` checkpointing).
pub(crate) struct LayerAttnCache<B: Backend> {
    pub(crate) x_norm: B::Buffer,
    pub(crate) q_raw: B::Buffer,
    pub(crate) q_normed: B::Buffer,
    pub(crate) q_rot: B::Buffer,
    pub(crate) k_raw: B::Buffer,
    pub(crate) k_normed: B::Buffer,
    pub(crate) k_rot: B::Buffer,
    pub(crate) v: B::Buffer,
    pub(crate) attn_out: B::Buffer,
    pub(crate) lse: B::Buffer,
    pub(crate) o_out: B::Buffer,
    pub(crate) h_mid: B::Buffer,
}

impl<B: Backend> LayerAttnCache<B> {
    fn allocate(dev: &B, cfg: &CausalLmConfig, s: usize) -> Result<Self> {
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        Ok(Self {
            x_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            q_raw: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            q_normed: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            q_rot: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            k_raw: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            k_normed: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            k_rot: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            lse: dev.alloc_buffer(s * cfg.num_attention_heads * 4, Placement::Device)?,
            o_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            h_mid: dev.alloc_buffer(s * d * 2, Placement::Device)?,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.x_norm.len_bytes()
            + self.q_raw.len_bytes()
            + self.q_normed.len_bytes()
            + self.q_rot.len_bytes()
            + self.k_raw.len_bytes()
            + self.k_normed.len_bytes()
            + self.k_rot.len_bytes()
            + self.v.len_bytes()
            + self.attn_out.len_bytes()
            + self.lse.len_bytes()
            + self.o_out.len_bytes()
            + self.h_mid.len_bytes()
    }
}

/// Full saved intermediates (attention + MLP) for one uncheckpointed layer.
pub(crate) struct LayerFullCache<B: Backend> {
    pub(crate) attn: LayerAttnCache<B>,
    pub(crate) mlp_norm: B::Buffer,
    pub(crate) gate: B::Buffer,
    pub(crate) up: B::Buffer,
    pub(crate) mlp_act: B::Buffer,
    pub(crate) down_out: B::Buffer,
}

impl<B: Backend> LayerFullCache<B> {
    fn allocate(dev: &B, cfg: &CausalLmConfig, s: usize) -> Result<Self> {
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        Ok(Self {
            attn: LayerAttnCache::allocate(dev, cfg, s)?,
            mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            down_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.attn.memory_bytes()
            + self.mlp_norm.len_bytes()
            + self.gate.len_bytes()
            + self.up.len_bytes()
            + self.mlp_act.len_bytes()
            + self.down_out.len_bytes()
    }
}

/// Per-layer saved activation storage strategy resolved from [`CheckpointingMode`].
pub(crate) enum LayerSavedActivations<B: Backend> {
    /// Fully checkpointed layer: recomputes entire forward pass from `layer_inputs[l]`.
    None,
    /// Selective checkpointing: stores attention outputs and recomputes only the MLP block.
    AttnOnly(Box<LayerAttnCache<B>>),
    /// Uncheckpointed layer: stores all attention + MLP activations (zero recomputation).
    Full(Box<LayerFullCache<B>>),
}

impl<B: Backend> LayerSavedActivations<B> {
    /// Allocates per-layer activation caches for all `cfg.num_hidden_layers` under `resolved`.
    pub(crate) fn allocate_layers(
        dev: &B,
        cfg: &CausalLmConfig,
        seq_cap: usize,
        resolved: CheckpointingMode,
    ) -> Result<Vec<Self>> {
        let n = cfg.num_hidden_layers;
        let mut out = Vec::with_capacity(n);
        for l in 0..n {
            let entry = match resolved {
                CheckpointingMode::Off => {
                    Self::Full(Box::new(LayerFullCache::allocate(dev, cfg, seq_cap)?))
                }
                CheckpointingMode::Selective => {
                    Self::AttnOnly(Box::new(LayerAttnCache::allocate(dev, cfg, seq_cap)?))
                }
                CheckpointingMode::EveryK(k) if k > 1 => {
                    if l.is_multiple_of(k) {
                        Self::None
                    } else {
                        Self::Full(Box::new(LayerFullCache::allocate(dev, cfg, seq_cap)?))
                    }
                }
                CheckpointingMode::Full
                | CheckpointingMode::Auto
                | CheckpointingMode::EveryK(_) => Self::None,
            };
            out.push(entry);
        }
        Ok(out)
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::None => 0,
            Self::AttnOnly(a) => a.memory_bytes(),
            Self::Full(f) => f.memory_bytes(),
        }
    }

    /// Projects this layer's saved cache + shared transient scratch into [`DecoderLayerBuffers`].
    pub(crate) fn bind_buffers<'a>(
        &'a self,
        shared: DecoderLayerBuffers<'a, B>,
    ) -> DecoderLayerBuffers<'a, B> {
        match self {
            Self::None => shared,
            Self::AttnOnly(a) => DecoderLayerBuffers {
                x_norm: &a.x_norm,
                q_raw: &a.q_raw,
                q_normed: &a.q_normed,
                q_rot: &a.q_rot,
                k_raw: &a.k_raw,
                k_normed: &a.k_normed,
                k_rot: &a.k_rot,
                v: &a.v,
                attn_out: &a.attn_out,
                lse: &a.lse,
                o_out: &a.o_out,
                h_mid: &a.h_mid,
                ..shared
            },
            Self::Full(f) => DecoderLayerBuffers {
                x_norm: &f.attn.x_norm,
                q_raw: &f.attn.q_raw,
                q_normed: &f.attn.q_normed,
                q_rot: &f.attn.q_rot,
                k_raw: &f.attn.k_raw,
                k_normed: &f.attn.k_normed,
                k_rot: &f.attn.k_rot,
                v: &f.attn.v,
                attn_out: &f.attn.attn_out,
                lse: &f.attn.lse,
                o_out: &f.attn.o_out,
                h_mid: &f.attn.h_mid,
                mlp_norm: &f.mlp_norm,
                gate: &f.gate,
                up: &f.up,
                mlp_act: &f.mlp_act,
                down_out: &f.down_out,
                ..shared
            },
        }
    }
}
