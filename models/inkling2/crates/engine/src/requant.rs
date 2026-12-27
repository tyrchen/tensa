//! Open-source Apache-2.0 2-bit / ternary + Block-Hadamard orthogonal rotation + EoRA low-rank
//! MoE weight backend (`RequantizedWeights`) and offline safetensors converter
//! (`clade:DES-525` §4.2, §5.2, `clade:PLAN-121` Phase 4.2).
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use safetensors::Dtype as StDtype;
use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tensa_ops::{
    BlockHadamardParams, LowBitMode, Q2EoraMoeParams, SharedLowBitOps, SharedNvfpOps,
    is_valid_hadamard_block_size,
};

pub use crate::requant_io::{load_requant_manifest_config, save_requantized_checkpoint};
use crate::{
    config::Inkling2TextConfig,
    error::{Inkling2Error, Result},
    kernels::Inkling2Kernels,
    requant_io::requantize_official_layer_host,
    schedule::PhysLayerIdx,
    weights::{Inkling2SideWeights, Inkling2WeightBackend, LinearTag, SharedDenseWeights},
    weights_io::load_raw_shaped,
};

/// On-disk metadata format tag written to `requant_config.json`.
pub const REQUANT_FORMAT_TAG: &str = "tensa-inkling2-q2-eora-v1";
const MAX_SCRATCH_TOKENS: usize = 1024;

/// Low-bit lattice mode for [`RequantizedWeights`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RequantExpertMode {
    /// Asymmetric 4-level 2-bit (`q in {0,1,2,3}`).
    Q2Asymmetric,
    /// Symmetric 3-level ternary (`{-s, 0, +s}`).
    Ternary,
}

impl RequantExpertMode {
    /// Converts to the corresponding `tensa-ops` [`LowBitMode`].
    #[inline]
    #[must_use]
    pub const fn to_ops(self) -> LowBitMode {
        match self {
            Self::Q2Asymmetric => LowBitMode::Q2Asymmetric,
            Self::Ternary => LowBitMode::Ternary,
        }
    }
}

/// Configuration governing Block-Hadamard rotation + 2-bit/ternary + EoRA MoE requantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub struct RequantConfig {
    /// Expert quantization lattice (`Q2Asymmetric` or `Ternary`).
    pub mode: RequantExpertMode,
    /// Quantization group size (multiple of 4, divides both `hidden_size` and
    /// `intermediate_size`).
    pub group_size: usize,
    /// Block-Hadamard orthogonal rotation block size (`0` disables rotation; else power of two in
    /// `16..=256`).
    pub hadamard_block_size: usize,
    /// Deterministic Rademacher diagonal sign seed (`0` = plain normalized FWHT).
    pub hadamard_seed: u32,
    /// EoRA low-rank residual adapter rank (`0` disables EoRA; typical `16` or `32`).
    pub eora_rank: usize,
}

impl Default for RequantConfig {
    fn default() -> Self {
        Self::q2_eora32()
    }
}

impl RequantConfig {
    /// Balanced 2-bit asymmetric + Block-Hadamard 64 + EoRA rank-32 preset.
    #[must_use]
    pub const fn q2_eora32() -> Self {
        Self {
            mode: RequantExpertMode::Q2Asymmetric,
            group_size: 64,
            hadamard_block_size: 64,
            hadamard_seed: 0x494E_4B32,
            eora_rank: 32,
        }
    }

    /// Symmetric ternary + Block-Hadamard 64 + EoRA rank-32 preset.
    #[must_use]
    pub const fn ternary_eora32() -> Self {
        Self {
            mode: RequantExpertMode::Ternary,
            group_size: 64,
            hadamard_block_size: 64,
            hadamard_seed: 0x494E_4B32,
            eora_rank: 32,
        }
    }

    /// Pure 2-bit asymmetric + Block-Hadamard 64 (`group_size = 128`, `eora_rank = 0`) targeting
    /// ultra-compact `<= 6.5 GiB` MoE footprint on 16–32 GB Macs.
    #[must_use]
    pub const fn q2_compact() -> Self {
        Self {
            mode: RequantExpertMode::Q2Asymmetric,
            group_size: 128,
            hadamard_block_size: 64,
            hadamard_seed: 0x494E_4B32,
            eora_rank: 0,
        }
    }

    /// Validates divisibility and range invariants against `cfg`.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidConfig`] when any parameter is incompatible with `cfg`.
    pub fn validate(&self, cfg: &Inkling2TextConfig) -> Result<()> {
        if self.group_size < 4 || !self.group_size.is_multiple_of(4) {
            return Err(Inkling2Error::InvalidConfig(format!(
                "requant group_size {} must be >= 4 and divisible by 4",
                self.group_size
            )));
        }
        if !cfg.hidden_size.is_multiple_of(self.group_size)
            || !cfg.intermediate_size.is_multiple_of(self.group_size)
        {
            return Err(Inkling2Error::InvalidConfig(format!(
                "requant group_size {} must divide hidden_size ({}) and intermediate_size ({})",
                self.group_size, cfg.hidden_size, cfg.intermediate_size
            )));
        }
        if self.hadamard_block_size > 0
            && (!is_valid_hadamard_block_size(self.hadamard_block_size)
                || !cfg.hidden_size.is_multiple_of(self.hadamard_block_size)
                || !cfg
                    .intermediate_size
                    .is_multiple_of(self.hadamard_block_size))
        {
            return Err(Inkling2Error::InvalidConfig(format!(
                "hadamard_block_size {} must be 0 or power-of-two in 16..=256 dividing D={} and \
                 I={}",
                self.hadamard_block_size, cfg.hidden_size, cfg.intermediate_size
            )));
        }
        let max_rank = 64usize.min(cfg.hidden_size).min(cfg.intermediate_size);
        if self.eora_rank > max_rank {
            return Err(Inkling2Error::InvalidConfig(format!(
                "eora_rank {} exceeds maximum supported rank {max_rank} for D={}, I={}",
                self.eora_rank, cfg.hidden_size, cfg.intermediate_size
            )));
        }
        Ok(())
    }
}

/// Breakdown of estimated resident bytes for a requantized checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct RequantMemoryEstimate {
    /// Packed 2-bit/ternary + scale/zero + EoRA MoE expert bytes across all physical layers.
    pub expert_bytes: u64,
    /// Non-expert BF16/FP32 weights (embed, unembed, attention, router, side weights).
    pub non_expert_bytes: u64,
    /// Total weight bytes (`expert_bytes + non_expert_bytes`).
    pub total_bytes: u64,
}

/// Estimates resident GPU weight footprint for `cfg` under `rcfg`.
#[must_use]
pub fn estimate_requantized_weight_bytes(
    cfg: &Inkling2TextConfig,
    rcfg: &RequantConfig,
) -> RequantMemoryEstimate {
    let l = cfg.num_hidden_layers as u64;
    let e = cfg.n_routed_experts as u64;
    let d = cfg.hidden_size as u64;
    let i = cfg.intermediate_size as u64;
    let gs = rcfg.group_size.max(4) as u64;
    let r = rcfg.eora_rank as u64;

    // Per expert: w13 is [2*I, D], w2 is [D, I]
    let w13_q2 = (2u64.saturating_mul(i)).saturating_mul(d / 4);
    let w13_meta = (2u64.saturating_mul(i))
        .saturating_mul(d / gs)
        .saturating_mul(4);
    let w13_eora = if r > 0 {
        r.saturating_mul(d)
            .saturating_add(2u64.saturating_mul(i).saturating_mul(r))
            .saturating_mul(2)
    } else {
        0
    };

    let w2_q2 = d.saturating_mul(i / 4);
    let w2_meta = d.saturating_mul(i / gs).saturating_mul(4);
    let w2_eora = if r > 0 {
        r.saturating_mul(i)
            .saturating_add(d.saturating_mul(r))
            .saturating_mul(2)
    } else {
        0
    };

    let per_expert = w13_q2
        .saturating_add(w13_meta)
        .saturating_add(w13_eora)
        .saturating_add(w2_q2)
        .saturating_add(w2_meta)
        .saturating_add(w2_eora);
    let expert_bytes = l.saturating_mul(e).saturating_mul(per_expert);

    // Non-expert dense BF16/FP32: embed + unembed + attention (Q/K/V/O/Gate/Rel/Sink) + router +
    // cross-pass MessageGate controllers + side norms/SConv/AttnRes queries.
    let vocab = cfg.vocab_size as u64;
    let q_dim = (cfg.num_attention_heads.saturating_mul(cfg.head_dim)) as u64;
    let kv_dim = (cfg.num_key_value_heads.saturating_mul(cfg.head_dim)) as u64;
    let rel_dim = (cfg.num_attention_heads.saturating_mul(cfg.d_rel)) as u64;
    let nh = cfg.num_attention_heads as u64;
    let embed_unembed = 2u64
        .saturating_mul(vocab)
        .saturating_mul(d)
        .saturating_mul(2);
    let attn_per_layer = q_dim
        .saturating_mul(d)
        .saturating_mul(3)
        .saturating_add(kv_dim.saturating_mul(d).saturating_mul(2))
        .saturating_add(rel_dim.saturating_mul(d))
        .saturating_add(nh.saturating_mul(d))
        .saturating_add(e.saturating_mul(d))
        .saturating_mul(2);
    let core_len = cfg
        .loop_config
        .core_end
        .saturating_sub(cfg.loop_config.core_start) as u64;
    let grank = cfg.loop_config.gate_rank as u64;
    let msg_gate_bytes = core_len
        .saturating_mul(16)
        .saturating_mul(grank)
        .saturating_mul(d)
        .saturating_mul(2);
    let side_bytes = l.saturating_mul(d).saturating_mul(64);
    let non_expert_bytes = embed_unembed
        .saturating_add(l.saturating_mul(attn_per_layer))
        .saturating_add(msg_gate_bytes)
        .saturating_add(side_bytes);

    RequantMemoryEstimate {
        expert_bytes,
        non_expert_bytes,
        total_bytes: expert_bytes.saturating_add(non_expert_bytes),
    }
}

#[derive(Debug)]
struct RequantLayerExperts<B: Backend> {
    w13_q2: B::Buffer,
    w13_scales: B::Buffer,
    w13_zeros: B::Buffer,
    w13_eora_a: Option<B::Buffer>,
    w13_eora_b: Option<B::Buffer>,
    w2_q2: B::Buffer,
    w2_scales: B::Buffer,
    w2_zeros: B::Buffer,
    w2_eora_a: Option<B::Buffer>,
    w2_eora_b: Option<B::Buffer>,
}

/// Pluggable [`Inkling2WeightBackend`] executing Block-Hadamard rotated 2-bit / ternary + EoRA
/// sparse MoE experts via [`SharedLowBitOps`].
#[derive(Debug)]
pub struct RequantizedWeights<B: Backend> {
    rcfg: RequantConfig,
    lowbit_ops: Arc<SharedLowBitOps<B>>,
    dense: SharedDenseWeights<B>,
    experts: Vec<RequantLayerExperts<B>>,
    rot_scratch: B::Buffer,
    eora_tmp: B::Buffer,
    max_scratch_tokens: usize,
    resident_bytes: u64,
}

impl<B: Backend> RequantizedWeights<B> {
    /// Returns the active [`RequantConfig`].
    #[must_use]
    pub const fn requant_config(&self) -> &RequantConfig {
        &self.rcfg
    }

    /// Loads an official `NVFP4`/`MXFP8` checkpoint directory and requantizes every physical
    /// layer's MoE experts on the fly into Block-Hadamard 2-bit/ternary + EoRA GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns validation, safetensors, quantization, or GPU allocation errors.
    pub fn from_official_dir(
        dev: &B,
        lowbit_ops: Arc<SharedLowBitOps<B>>,
        dir: &Path,
        cfg: &Inkling2TextConfig,
        rcfg: RequantConfig,
    ) -> Result<Self> {
        cfg.validate()?;
        rcfg.validate(cfg)?;
        let repo = SafetensorsRepo::open(dir)?;
        let dense = SharedDenseWeights::load_from_repo(dev, &repo, cfg)?;

        let mut experts = Vec::with_capacity(cfg.num_hidden_layers);
        let mut exp_bytes = 0u64;
        for layer_idx in 0..cfg.num_hidden_layers {
            let (q_layer, bytes) = requantize_official_layer(dev, &repo, cfg, layer_idx, &rcfg)?;
            exp_bytes = exp_bytes.saturating_add(bytes);
            experts.push(q_layer);
        }

        Self::assemble(dev, lowbit_ops, dense, experts, rcfg, exp_bytes)
    }

    /// Loads a pre-converted Apache-2.0 `tensa-inkling2-q2-eora-v1` checkpoint directory created by
    /// [`save_requantized_checkpoint`].
    ///
    /// # Errors
    ///
    /// Returns I/O, metadata, safetensors, or GPU allocation errors.
    pub fn load_from_requant_dir(
        dev: &B,
        lowbit_ops: Arc<SharedLowBitOps<B>>,
        dir: &Path,
        cfg: &Inkling2TextConfig,
    ) -> Result<Self> {
        cfg.validate()?;
        let rcfg = load_requant_manifest_config(dir, cfg)?.ok_or_else(|| {
            Inkling2Error::InvalidConfig(format!(
                "missing requant_config.json in {}",
                dir.display()
            ))
        })?;

        let repo = SafetensorsRepo::open(dir)?;
        let dense = SharedDenseWeights::load_from_repo(dev, &repo, cfg)?;
        let e = cfg.n_routed_experts;
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let gs = rcfg.group_size;
        let r = rcfg.eora_rank;

        let mut experts = Vec::with_capacity(cfg.num_hidden_layers);
        let mut exp_bytes = 0u64;
        let mut track = |buf: B::Buffer| -> B::Buffer {
            exp_bytes = exp_bytes.saturating_add(buf.len_bytes() as u64);
            buf
        };
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.llm.layers.{l}.mlp.experts");
            let w13_q2 = track(load_raw_shaped(
                dev,
                &repo,
                &format!("{p}.w13_q2"),
                StDtype::U8,
                &[e, 2 * inter, d / 4],
            )?);
            let w13_scales = track(load_raw_shaped(
                dev,
                &repo,
                &format!("{p}.w13_scales_f16"),
                StDtype::F16,
                &[e, 2 * inter, d / gs],
            )?);
            let w13_zeros = track(load_raw_shaped(
                dev,
                &repo,
                &format!("{p}.w13_zeros_f16"),
                StDtype::F16,
                &[e, 2 * inter, d / gs],
            )?);
            let (w13_eora_a, w13_eora_b) = if r > 0 {
                (
                    Some(track(load_raw_shaped(
                        dev,
                        &repo,
                        &format!("{p}.w13_eora_a"),
                        StDtype::BF16,
                        &[e, r, d],
                    )?)),
                    Some(track(load_raw_shaped(
                        dev,
                        &repo,
                        &format!("{p}.w13_eora_b"),
                        StDtype::BF16,
                        &[e, 2 * inter, r],
                    )?)),
                )
            } else {
                (None, None)
            };

            let w2_q2 = track(load_raw_shaped(
                dev,
                &repo,
                &format!("{p}.w2_q2"),
                StDtype::U8,
                &[e, d, inter / 4],
            )?);
            let w2_scales = track(load_raw_shaped(
                dev,
                &repo,
                &format!("{p}.w2_scales_f16"),
                StDtype::F16,
                &[e, d, inter / gs],
            )?);
            let w2_zeros = track(load_raw_shaped(
                dev,
                &repo,
                &format!("{p}.w2_zeros_f16"),
                StDtype::F16,
                &[e, d, inter / gs],
            )?);
            let (w2_eora_a, w2_eora_b) = if r > 0 {
                (
                    Some(track(load_raw_shaped(
                        dev,
                        &repo,
                        &format!("{p}.w2_eora_a"),
                        StDtype::BF16,
                        &[e, r, inter],
                    )?)),
                    Some(track(load_raw_shaped(
                        dev,
                        &repo,
                        &format!("{p}.w2_eora_b"),
                        StDtype::BF16,
                        &[e, d, r],
                    )?)),
                )
            } else {
                (None, None)
            };
            experts.push(RequantLayerExperts {
                w13_q2,
                w13_scales,
                w13_zeros,
                w13_eora_a,
                w13_eora_b,
                w2_q2,
                w2_scales,
                w2_zeros,
                w2_eora_a,
                w2_eora_b,
            });
        }
        Self::assemble(dev, lowbit_ops, dense, experts, rcfg, exp_bytes)
    }

    fn assemble(
        dev: &B,
        lowbit_ops: Arc<SharedLowBitOps<B>>,
        dense: SharedDenseWeights<B>,
        experts: Vec<RequantLayerExperts<B>>,
        rcfg: RequantConfig,
        exp_bytes: u64,
    ) -> Result<Self> {
        let d = dense.cfg.hidden_size;
        let tk = dense.cfg.num_experts_per_tok;
        let rot_bytes = if rcfg.hadamard_block_size > 0 {
            MAX_SCRATCH_TOKENS
                .checked_mul(d)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| {
                    Inkling2Error::InvalidConfig("rot_scratch byte length overflow".to_owned())
                })?
                .max(64)
        } else {
            64
        };
        let eora_bytes = if rcfg.eora_rank > 0 {
            MAX_SCRATCH_TOKENS
                .checked_mul(tk)
                .and_then(|v| v.checked_mul(rcfg.eora_rank))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    Inkling2Error::InvalidConfig("eora_tmp byte length overflow".to_owned())
                })?
                .max(64)
        } else {
            64
        };
        let rot_scratch = dev.alloc_zeroed_buffer(rot_bytes, Placement::Device)?;
        let eora_tmp = dev.alloc_zeroed_buffer(eora_bytes, Placement::Device)?;
        let resident_bytes = dense
            .resident_bytes
            .saturating_add(exp_bytes)
            .saturating_add(rot_scratch.len_bytes() as u64)
            .saturating_add(eora_tmp.len_bytes() as u64);
        Ok(Self {
            rcfg,
            lowbit_ops,
            dense,
            experts,
            rot_scratch,
            eora_tmp,
            max_scratch_tokens: MAX_SCRATCH_TOKENS,
            resident_bytes,
        })
    }
}

impl<B: Backend> Inkling2WeightBackend<B> for RequantizedWeights<B> {
    fn embed_norm_bf16(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        token_ids: B::View<'_>,
        out_bf16: B::View<'_>,
        num_tokens: usize,
        eps: f32,
    ) -> Result<()> {
        self.dense
            .embed_norm_bf16(enc, kernels, token_ids, out_bf16, num_tokens, eps)
    }

    fn linear_proj(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        tag: LinearTag,
        phys: PhysLayerIdx,
        x: B::View<'_>,
        out: B::View<'_>,
        m: usize,
        x_is_f32: bool,
        out_is_f32: bool,
    ) -> Result<()> {
        self.dense
            .linear_proj(enc, kernels, tag, phys, x, out, m, x_is_f32, out_is_f32)
    }

    fn moe_forward_f32(
        &self,
        enc: &mut B::Batch,
        _nvfp_ops: &SharedNvfpOps<B>,
        phys: PhysLayerIdx,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        num_tokens: usize,
    ) -> Result<()> {
        let needs_scratch = self.rcfg.hadamard_block_size > 0 || self.rcfg.eora_rank > 0;
        if needs_scratch && num_tokens > self.max_scratch_tokens {
            return Err(Inkling2Error::InvalidArgs(format!(
                "RequantizedWeights batch num_tokens={num_tokens} exceeds scratch ceiling {}",
                self.max_scratch_tokens
            )));
        }
        let exp = self.experts.get(phys.as_usize()).ok_or_else(|| {
            Inkling2Error::InvalidArgs(format!("physical layer {:?} out of range", phys))
        })?;
        let d = self.dense.cfg.hidden_size;
        let inter = self.dense.cfg.intermediate_size;
        let tk = self.dense.cfg.num_experts_per_tok;
        let ne = self.dense.cfg.n_routed_experts;

        let p13 = Q2EoraMoeParams {
            num_tokens: num_tokens as u32,
            top_k: tk as u32,
            num_experts: ne as u32,
            out_dim: inter as u32,
            in_dim: d as u32,
            group_size: self.rcfg.group_size as u32,
            eora_rank: self.rcfg.eora_rank as u32,
            mode: 0,
            gate_softcap: self.dense.cfg.mlp_gate_softcap,
            up_softcap: self.dense.cfg.mlp_up_softcap,
            pad0: 0,
            pad1: 0,
        };
        let eora_tmp_view = (self.rcfg.eora_rank > 0).then(|| self.eora_tmp.view());

        if self.rcfg.hadamard_block_size > 0 {
            self.lowbit_ops.block_hadamard_ortho_rot_bf16(
                enc,
                x_bf16,
                self.rot_scratch.view(),
                BlockHadamardParams {
                    num_rows: num_tokens as u32,
                    dim: d as u32,
                    block_size: self.rcfg.hadamard_block_size as u32,
                    sign_seed: self.rcfg.hadamard_seed,
                    inverse: 0,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
            )?;
            enc.barrier()?;
            self.lowbit_ops.moe_q2_eora_gate_up_bf16(
                enc,
                self.rot_scratch.view(),
                B::reborrow(topk_idx_u32),
                exp.w13_q2.view(),
                exp.w13_scales.view(),
                exp.w13_zeros.view(),
                exp.w13_eora_a.as_ref().map(DeviceBuffer::view),
                exp.w13_eora_b.as_ref().map(DeviceBuffer::view),
                eora_tmp_view,
                B::reborrow(inter_bf16),
                p13,
            )?;
        } else {
            self.lowbit_ops.moe_q2_eora_gate_up_bf16(
                enc,
                x_bf16,
                B::reborrow(topk_idx_u32),
                exp.w13_q2.view(),
                exp.w13_scales.view(),
                exp.w13_zeros.view(),
                exp.w13_eora_a.as_ref().map(DeviceBuffer::view),
                exp.w13_eora_b.as_ref().map(DeviceBuffer::view),
                eora_tmp_view,
                B::reborrow(inter_bf16),
                p13,
            )?;
        }

        // Rotate MoE intermediate activations in-place when Block-Hadamard is enabled
        if self.rcfg.hadamard_block_size > 0 {
            enc.barrier()?;
            self.lowbit_ops.block_hadamard_ortho_rot_bf16(
                enc,
                B::reborrow(inter_bf16),
                B::reborrow(inter_bf16),
                BlockHadamardParams {
                    num_rows: (num_tokens * tk) as u32,
                    dim: inter as u32,
                    block_size: self.rcfg.hadamard_block_size as u32,
                    sign_seed: self.rcfg.hadamard_seed,
                    inverse: 0,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
            )?;
        }

        let p2 = Q2EoraMoeParams {
            num_tokens: num_tokens as u32,
            top_k: tk as u32,
            num_experts: ne as u32,
            out_dim: d as u32,
            in_dim: inter as u32,
            group_size: self.rcfg.group_size as u32,
            eora_rank: self.rcfg.eora_rank as u32,
            mode: 1,
            gate_softcap: self.dense.cfg.mlp_gate_softcap,
            up_softcap: self.dense.cfg.mlp_up_softcap,
            pad0: 0,
            pad1: 0,
        };
        let eora_tmp_view2 = (self.rcfg.eora_rank > 0).then(|| self.eora_tmp.view());
        enc.barrier()?;
        self.lowbit_ops.moe_q2_eora_down_f32(
            enc,
            inter_bf16,
            topk_idx_u32,
            topk_w_f32,
            exp.w2_q2.view(),
            exp.w2_scales.view(),
            exp.w2_zeros.view(),
            exp.w2_eora_a.as_ref().map(DeviceBuffer::view),
            exp.w2_eora_b.as_ref().map(DeviceBuffer::view),
            eora_tmp_view2,
            out_f32,
            p2,
        )?;
        Ok(())
    }

    fn lm_head_f32(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        x_bf16: B::View<'_>,
        logits_f32: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        self.dense.lm_head_f32(enc, kernels, x_bf16, logits_f32, m)
    }

    fn lm_head_bf16(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        x_bf16: B::View<'_>,
        logits_bf16: B::View<'_>,
        m: usize,
    ) -> Result<bool> {
        self.dense
            .lm_head_bf16(enc, kernels, x_bf16, logits_bf16, m)?;
        Ok(true)
    }

    fn unembed_view(&self) -> Option<B::View<'_>> {
        Some(self.dense.unembed_view())
    }

    fn side_weights(&self) -> &Inkling2SideWeights<B> {
        &self.dense.side
    }

    fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
}

fn requantize_official_layer<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    cfg: &Inkling2TextConfig,
    layer_idx: usize,
    rcfg: &RequantConfig,
) -> Result<(RequantLayerExperts<B>, u64)> {
    let host = requantize_official_layer_host(repo, cfg, layer_idx, rcfg)?;
    let mut bytes = 0u64;
    let mut track = |buf: B::Buffer| -> B::Buffer {
        bytes = bytes.saturating_add(buf.len_bytes() as u64);
        buf
    };
    let w13_q2 = track(dev.device_buffer_from_slice(&host.w13_q2)?);
    let w13_scales = track(dev.device_buffer_from_slice(&host.w13_scales)?);
    let w13_zeros = track(dev.device_buffer_from_slice(&host.w13_zeros)?);
    let w13_eora_a = (!host.w13_eora_a.is_empty())
        .then(|| dev.device_buffer_from_slice(&host.w13_eora_a))
        .transpose()?
        .map(&mut track);
    let w13_eora_b = (!host.w13_eora_b.is_empty())
        .then(|| dev.device_buffer_from_slice(&host.w13_eora_b))
        .transpose()?
        .map(&mut track);

    let w2_q2 = track(dev.device_buffer_from_slice(&host.w2_q2)?);
    let w2_scales = track(dev.device_buffer_from_slice(&host.w2_scales)?);
    let w2_zeros = track(dev.device_buffer_from_slice(&host.w2_zeros)?);
    let w2_eora_a = (!host.w2_eora_a.is_empty())
        .then(|| dev.device_buffer_from_slice(&host.w2_eora_a))
        .transpose()?
        .map(&mut track);
    let w2_eora_b = (!host.w2_eora_b.is_empty())
        .then(|| dev.device_buffer_from_slice(&host.w2_eora_b))
        .transpose()?
        .map(&mut track);

    Ok((
        RequantLayerExperts {
            w13_q2,
            w13_scales,
            w13_zeros,
            w13_eora_a,
            w13_eora_b,
            w2_q2,
            w2_scales,
            w2_zeros,
            w2_eora_a,
            w2_eora_b,
        },
        bytes,
    ))
}
