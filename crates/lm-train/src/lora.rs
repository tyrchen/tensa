//! Zero-PyTorch dense Causal LM LoRA / QLoRA / LoRA+ / 8-bit AdamW trainer with `1.00 MiB`
//! Apple Cut Cross-Entropy (CCE), per-layer activation checkpointing, in-memory adapter snapshots,
//! and atomic full-state checkpointing (`clade:RES-233`, Stage A).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
    sync::Arc,
};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{
    ADAMW_Q8_BLOCK_SIZE, AdamWStepParams, CCE_IGNORE_INDEX, CceParams, CceScratch, ReadoutLossMode,
    SdpaBwdParams, SdpaMaskMode,
};

use crate::{
    checkpoint::{TrainingResumeMeta, write_atomic_dir},
    config::CausalLmConfig,
    data::CausalExample,
    decoder::{
        DecoderLayerBuffers, LayerAttnMode, LayerLoraAdd, LoraProjRef, encode_decoder_layer_forward,
    },
    error::{LmTrainError, Result},
    model::{CausalLmModel, decode_bf16_bytes},
};

/// Target linear projection for Causal LM LoRA adaptation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraTarget {
    /// `self_attn.q_proj`
    QProj,
    /// `self_attn.k_proj`
    KProj,
    /// `self_attn.v_proj`
    VProj,
    /// `self_attn.o_proj`
    OProj,
    /// `mlp.gate_proj`
    GateProj,
    /// `mlp.up_proj`
    UpProj,
    /// `mlp.down_proj`
    DownProj,
}

impl LoraTarget {
    /// All 7 standard decoder linear projections.
    #[must_use]
    pub fn all() -> Vec<Self> {
        vec![
            Self::QProj,
            Self::KProj,
            Self::VProj,
            Self::OProj,
            Self::GateProj,
            Self::UpProj,
            Self::DownProj,
        ]
    }

    /// Attention-only projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
    #[must_use]
    pub fn attention() -> Vec<Self> {
        vec![Self::QProj, Self::KProj, Self::VProj, Self::OProj]
    }

    /// MLP/FFN-only projections (`gate_proj`, `up_proj`, `down_proj`).
    #[must_use]
    pub fn mlp() -> Vec<Self> {
        vec![Self::GateProj, Self::UpProj, Self::DownProj]
    }

    /// Parses a LoRA target specification (`"all"`, `"attn"`, `"mlp"`, or comma-separated names
    /// such as `"q_proj,v_proj"` / `"q,k,v,o"`).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] on unknown target names or empty specs.
    pub fn parse_spec(spec: &str) -> Result<Vec<Self>> {
        let trimmed = spec.trim().to_ascii_lowercase();
        if trimmed.is_empty() || trimmed == "all" {
            return Ok(Self::all());
        }
        if matches!(trimmed.as_str(), "attn" | "attention") {
            return Ok(Self::attention());
        }
        if matches!(trimmed.as_str(), "mlp" | "ffn") {
            return Ok(Self::mlp());
        }
        let mut out = Vec::new();
        for tok in trimmed.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let target = match t {
                "q" | "q_proj" => Self::QProj,
                "k" | "k_proj" => Self::KProj,
                "v" | "v_proj" => Self::VProj,
                "o" | "o_proj" => Self::OProj,
                "gate" | "gate_proj" => Self::GateProj,
                "up" | "up_proj" => Self::UpProj,
                "down" | "down_proj" => Self::DownProj,
                other => {
                    return Err(LmTrainError::Config(format!(
                        "unknown LoRA target `{other}` (expected `all`, `attn`, `mlp`, or \
                         comma-separated q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj)"
                    )));
                }
            };
            if !out.contains(&target) {
                out.push(target);
            }
        }
        if out.is_empty() {
            return Err(LmTrainError::Config(
                "LoRA targets list must not be empty".to_owned(),
            ));
        }
        Ok(out)
    }

    /// Standard HuggingFace PEFT `target_modules` short name.
    #[must_use]
    pub const fn peft_module_name(self) -> &'static str {
        match self {
            Self::QProj => "q_proj",
            Self::KProj => "k_proj",
            Self::VProj => "v_proj",
            Self::OProj => "o_proj",
            Self::GateProj => "gate_proj",
            Self::UpProj => "up_proj",
            Self::DownProj => "down_proj",
        }
    }

    /// Subpath beneath `model.layers.{l}.`.
    #[must_use]
    pub const fn layer_subpath(self) -> &'static str {
        match self {
            Self::QProj => "self_attn.q_proj",
            Self::KProj => "self_attn.k_proj",
            Self::VProj => "self_attn.v_proj",
            Self::OProj => "self_attn.o_proj",
            Self::GateProj => "mlp.gate_proj",
            Self::UpProj => "mlp.up_proj",
            Self::DownProj => "mlp.down_proj",
        }
    }
}

/// Hyperparameters for [`CausalLoraTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalLoraConfig {
    /// Low-rank adapter dimension `r` (`1..=1024`).
    pub rank: usize,
    /// Scaling numerator `alpha` (`scale = alpha / r`).
    pub alpha: f32,
    /// Adapted linear projections.
    pub targets: Vec<LoraTarget>,
    /// Optional `[start, end)` layer range (`None` adapts all layers `0..L`).
    pub layer_range: Option<(usize, usize)>,
    /// Decoupled AdamW weight decay.
    pub weight_decay: f32,
    /// Global L2 gradient clipping threshold (`<= 0.0` disables clipping).
    pub grad_clip_norm: f32,
    /// AdamW `beta1`.
    pub beta1: f32,
    /// AdamW `beta2`.
    pub beta2: f32,
    /// AdamW numerical stability epsilon.
    pub eps: f32,
    /// LoRA+ B-matrix learning-rate multiplier (`1.0` = standard LoRA, `4.0` = LoRA+).
    pub lora_plus_b_lr_ratio: f32,
    /// Enable 8-bit block-quantized AdamW (`3.94x` smaller optimizer state).
    pub optimizer_8bit: bool,
    /// Deterministic PRNG seed for Kaiming-uniform `A` initialization.
    pub seed: u64,
    /// Apple CCE sequence chunk size (default `128`).
    pub cce_chunk_s: usize,
    /// Apple CCE vocabulary tile width (default `4096`; `128 * 4096 * 2 B = 1.00 MiB`).
    pub cce_chunk_v: usize,
    /// Optional NEFTune uniform embedding noise magnitude `alpha` (`0.0` disables; typical value
    /// `5.0` improves small-dataset SFT generalization with zero extra VRAM).
    #[serde(default)]
    pub neftune_noise_alpha: f32,
}

impl Default for CausalLoraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
            targets: LoraTarget::all(),
            layer_range: None,
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            lora_plus_b_lr_ratio: 1.0,
            optimizer_8bit: false,
            seed: 42,
            cce_chunk_s: 128,
            cce_chunk_v: 4096,
            neftune_noise_alpha: 0.0,
        }
    }
}

impl CausalLoraConfig {
    /// Scaling factor `alpha / rank`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    /// Validates configuration against model layer count.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] on invalid parameters.
    pub fn validate(&self, num_layers: usize) -> Result<()> {
        if self.rank == 0 || self.rank > 1024 {
            return Err(LmTrainError::Config(format!(
                "rank must be in 1..=1024, got {}",
                self.rank
            )));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "alpha must be finite and > 0, got {}",
                self.alpha
            )));
        }
        if !self.neftune_noise_alpha.is_finite() || self.neftune_noise_alpha < 0.0 {
            return Err(LmTrainError::Config(format!(
                "neftune_noise_alpha must be finite and >= 0, got {}",
                self.neftune_noise_alpha
            )));
        }
        if self.targets.is_empty() {
            return Err(LmTrainError::Config(
                "targets must contain at least one LoraTarget".to_owned(),
            ));
        }
        if !self.lora_plus_b_lr_ratio.is_finite() || self.lora_plus_b_lr_ratio <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "lora_plus_b_lr_ratio must be finite and > 0, got {}",
                self.lora_plus_b_lr_ratio
            )));
        }
        if let Some((start, end)) = self.layer_range
            && (start >= end || end > num_layers)
        {
            return Err(LmTrainError::Config(format!(
                "invalid layer_range ({start}, {end}) for num_layers={num_layers}"
            )));
        }
        if self.cce_chunk_s == 0 || self.cce_chunk_v == 0 {
            return Err(LmTrainError::Config(
                "cce_chunk_s and cce_chunk_v must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Forward-only log-probability evaluation result for one [`CausalExample`].
#[derive(Debug, Clone)]
pub struct CausalForwardOutput {
    /// Per-position target log-probabilities `log p(targets[t] | x[..=t])` (`0.0` at masked
    /// `CCE_IGNORE_INDEX` positions).
    pub logprobs: Vec<f32>,
    /// Mean negative log-likelihood across supervised positions.
    pub mean_nll: f64,
    /// Number of supervised (non-masked) tokens.
    pub supervised_tokens: usize,
}

/// Diagnostics returned by [`CausalLoraTrainer::forward_backward_sft`] or
/// [`CausalLoraTrainer::forward_backward_linear`].
#[derive(Debug, Clone)]
pub struct CausalStepStats {
    /// Sum of per-token losses returned by Apple CCE.
    pub total_loss: f64,
    /// Mean NLL across supervised tokens (`-mean(logprob)`).
    pub mean_nll: f64,
    /// Number of supervised tokens in this sequence.
    pub supervised_tokens: usize,
    /// Per-position target log-probabilities from the forward pass.
    pub logprobs: Vec<f32>,
}

/// Diagnostics returned by [`CausalLoraTrainer::optim_step`].
#[derive(Debug, Clone, Copy)]
pub struct OptimStepStats {
    /// Completed optimizer step count.
    pub step: u64,
    /// Learning rate applied to `A` matrices (`B` receives `lr * lora_plus_b_lr_ratio`).
    pub lr: f32,
    /// Global pre-clip L2 gradient norm.
    pub grad_norm: f32,
    /// Applied gradient scaling factor (`<= 1.0` when clipped).
    pub grad_scale: f32,
}

/// Lightweight host-memory snapshot of all LoRA `(A, B)` weights (for reference scoring,
/// multi-branch comparison, or rollback without extra GPU VRAM).
#[derive(Debug, Clone)]
pub struct LoraAdapterSnapshot {
    /// Optimizer step at snapshot time.
    pub step: u64,
    /// Map from `"layers.{l}.{sub}"` -> `(a_f32, b_f32)`.
    pub weights: BTreeMap<String, (Vec<f32>, Vec<f32>)>,
}

pub(crate) enum AdamState<B: Backend> {
    Fp32 {
        m: B::Buffer,
        v: B::Buffer,
    },
    Q8 {
        m_q8: B::Buffer,
        m_abs: B::Buffer,
        v_q8: B::Buffer,
        v_abs: B::Buffer,
    },
}

impl<B: Backend> AdamState<B> {
    pub(crate) fn allocate(dev: &B, count: usize, q8: bool) -> Result<Self> {
        if q8 {
            let blocks = count.div_ceil(ADAMW_Q8_BLOCK_SIZE);
            let q8_bytes = count.next_multiple_of(4);
            Ok(Self::Q8 {
                m_q8: dev.alloc_zeroed_buffer(q8_bytes, Placement::Device)?,
                m_abs: dev.alloc_zeroed_buffer(blocks * 4, Placement::Device)?,
                v_q8: dev.alloc_zeroed_buffer(q8_bytes, Placement::Device)?,
                v_abs: dev.alloc_zeroed_buffer(blocks * 4, Placement::Device)?,
            })
        } else {
            Ok(Self::Fp32 {
                m: dev.alloc_zeroed_buffer(count * 4, Placement::Device)?,
                v: dev.alloc_zeroed_buffer(count * 4, Placement::Device)?,
            })
        }
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Fp32 { m, v } => m.len_bytes() + v.len_bytes(),
            Self::Q8 {
                m_q8,
                m_abs,
                v_q8,
                v_abs,
            } => m_q8.len_bytes() + m_abs.len_bytes() + v_q8.len_bytes() + v_abs.len_bytes(),
        }
    }
}

pub(crate) struct LoraParam<B: Backend> {
    pub layer: usize,
    pub target: LoraTarget,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub a_f32: B::Buffer,
    pub a_bf16: B::Buffer,
    pub a_grad: B::Buffer,
    a_opt: AdamState<B>,
    pub b_f32: B::Buffer,
    pub b_bf16: B::Buffer,
    pub b_grad: B::Buffer,
    b_opt: AdamState<B>,
}

impl<B: Backend> LoraParam<B> {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        dev: &B,
        layer: usize,
        target: LoraTarget,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        optimizer_8bit: bool,
        rng: &mut SplitMix64,
    ) -> Result<Self> {
        let a_n = rank * in_dim;
        let b_n = out_dim * rank;
        // Kaiming uniform initialization for A: U(-bound, +bound), bound = sqrt(1 / in_dim)
        #[allow(clippy::cast_precision_loss)]
        let bound = (1.0_f64 / (in_dim as f64)).sqrt();
        let mut a_f32_host = Vec::with_capacity(a_n);
        let mut a_bf16_host = Vec::with_capacity(a_n);
        for _ in 0..a_n {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((rng.next_f64() * 2.0 - 1.0) * bound) as f32;
            a_f32_host.push(v);
            a_bf16_host.push(bf16::from_f32(v));
        }

        let a_f32 = dev.device_buffer_from_slice(&a_f32_host)?;
        let a_bf16 = dev.device_buffer_from_slice(&a_bf16_host)?;
        let a_grad = dev.alloc_zeroed_buffer(a_n * 4, Placement::Device)?;
        let a_opt = AdamState::allocate(dev, a_n, optimizer_8bit)?;

        // B initialized to exact zero -> model starts strictly identical to base weights!
        let b_f32 = dev.alloc_zeroed_buffer(b_n * 4, Placement::Device)?;
        let b_bf16 = dev.alloc_zeroed_buffer(b_n * 2, Placement::Device)?;
        let b_grad = dev.alloc_zeroed_buffer(b_n * 4, Placement::Device)?;
        let b_opt = AdamState::allocate(dev, b_n, optimizer_8bit)?;

        Ok(Self {
            layer,
            target,
            in_dim,
            out_dim,
            rank,
            a_f32,
            a_bf16,
            a_grad,
            a_opt,
            b_f32,
            b_bf16,
            b_grad,
            b_opt,
        })
    }

    const fn param_count(&self) -> usize {
        self.rank * self.in_dim + self.out_dim * self.rank
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.a_f32.len_bytes()
            + self.a_bf16.len_bytes()
            + self.a_grad.len_bytes()
            + self.a_opt.memory_bytes()
            + self.b_f32.len_bytes()
            + self.b_bf16.len_bytes()
            + self.b_grad.len_bytes()
            + self.b_opt.memory_bytes()
    }

    fn key(&self) -> String {
        format!("layers.{}.{}", self.layer, self.target.layer_subpath())
    }
}

pub(crate) struct LayerLora<B: Backend> {
    pub q: Option<LoraParam<B>>,
    pub k: Option<LoraParam<B>>,
    pub v: Option<LoraParam<B>>,
    pub o: Option<LoraParam<B>>,
    pub gate: Option<LoraParam<B>>,
    pub up: Option<LoraParam<B>>,
    pub down: Option<LoraParam<B>>,
}

impl<B: Backend> LayerLora<B> {
    fn iter(&self) -> impl Iterator<Item = &LoraParam<B>> {
        [
            self.q.as_ref(),
            self.k.as_ref(),
            self.v.as_ref(),
            self.o.as_ref(),
            self.gate.as_ref(),
            self.up.as_ref(),
            self.down.as_ref(),
        ]
        .into_iter()
        .flatten()
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = &mut LoraParam<B>> {
        [
            self.q.as_mut(),
            self.k.as_mut(),
            self.v.as_mut(),
            self.o.as_mut(),
            self.gate.as_mut(),
            self.up.as_mut(),
            self.down.as_mut(),
        ]
        .into_iter()
        .flatten()
    }

    pub(crate) fn as_layer_lora_add<'a>(
        &'a self,
        scale: f32,
        lora_u: &'a B::Buffer,
        lora_delta: &'a B::Buffer,
    ) -> LayerLoraAdd<'a, B> {
        let to_ref = |p: &'a LoraParam<B>| LoraProjRef {
            a_bf16: &p.a_bf16,
            b_bf16: &p.b_bf16,
            rank: p.rank,
            in_dim: p.in_dim,
            out_dim: p.out_dim,
        };
        LayerLoraAdd {
            q: self.q.as_ref().map(to_ref),
            k: self.k.as_ref().map(to_ref),
            v: self.v.as_ref().map(to_ref),
            o: self.o.as_ref().map(to_ref),
            gate: self.gate.as_ref().map(to_ref),
            up: self.up.as_ref().map(to_ref),
            down: self.down.as_ref().map(to_ref),
            scale,
            lora_u,
            lora_delta,
        }
    }
}

pub(crate) struct RopeCache<B: Backend> {
    pub max_seq: usize,
    pub cos: B::Buffer,
    pub sin: B::Buffer,
}

impl<B: Backend> RopeCache<B> {
    pub(crate) fn build(dev: &B, cfg: &CausalLmConfig, max_seq: usize) -> Result<Self> {
        let half_d = cfg.head_dim / 2;
        let mut cos = vec![0.0_f32; max_seq * half_d];
        let mut sin = vec![0.0_f32; max_seq * half_d];
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        for pos in 0..max_seq {
            for i in 0..half_d {
                let exp = (2 * i) as f64 / (cfg.head_dim as f64);
                let freq = 1.0_f64 / cfg.rope_theta.powf(exp);
                let ang = (pos as f64) * freq;
                cos[pos * half_d + i] = ang.cos() as f32;
                sin[pos * half_d + i] = ang.sin() as f32;
            }
        }
        Ok(Self {
            max_seq,
            cos: dev.device_buffer_from_slice(&cos)?,
            sin: dev.device_buffer_from_slice(&sin)?,
        })
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &CausalLmConfig,
        needed: usize,
    ) -> Result<()> {
        if needed > self.max_seq {
            let next = needed.next_power_of_two().max(512);
            *self = Self::build(dev, cfg, next)?;
        }
        Ok(())
    }
}

/// Byte-aligned contiguous token range of one sequence inside a packed varlen micro-batch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedSeq {
    pub(crate) offset: usize,
    pub(crate) len: usize,
}

/// Static GPU activation workspace sized to `max_seq` (reused across all layers & steps).
pub(crate) struct TrainScratch<B: Backend> {
    max_seq: usize,
    layer_inputs: Vec<B::Buffer>,
    pre_final_hidden: B::Buffer,
    final_hidden: B::Buffer,
    x_norm: B::Buffer,
    q_raw: B::Buffer,
    q_normed: B::Buffer,
    q_rot: B::Buffer,
    k_raw: B::Buffer,
    k_normed: B::Buffer,
    k_rot: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    lse: B::Buffer,
    sdpa_delta: B::Buffer,
    o_out: B::Buffer,
    h_mid: B::Buffer,
    mlp_norm: B::Buffer,
    gate: B::Buffer,
    up: B::Buffer,
    mlp_act: B::Buffer,
    down_out: B::Buffer,
    // Backward workspace
    dh: B::Buffer,
    d_final: B::Buffer,
    d_mlp_act: B::Buffer,
    d_gate: B::Buffer,
    d_up: B::Buffer,
    d_mlp_norm: B::Buffer,
    d_attn_out: B::Buffer,
    d_qr: B::Buffer,
    d_kr_f32: B::Buffer,
    d_v_f32: B::Buffer,
    d_kr_bf16: B::Buffer,
    d_v_bf16: B::Buffer,
    d_qn: B::Buffer,
    d_kn: B::Buffer,
    d_q: B::Buffer,
    d_k: B::Buffer,
    d_x_norm: B::Buffer,
    // LoRA temporary buffers
    pub(crate) lora_u: B::Buffer,
    lora_du: B::Buffer,
    pub(crate) lora_delta: B::Buffer,
    // Per-token loss & logprob host-readable buffers
    loss_host: B::Buffer,
    logprob_host: B::Buffer,
    // Global grad norm partial accumulator
    norm_partial: B::Buffer,
}

impl<B: Backend> TrainScratch<B> {
    fn allocate(dev: &B, cfg: &CausalLmConfig, rank: usize, max_seq: usize) -> Result<Self> {
        let s = max_seq.max(16);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let max_proj = d.max(q_dim).max(kv_dim).max(inter);

        let mut layer_inputs = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layer_inputs.push(dev.alloc_buffer(s * d * 2, Placement::Device)?);
        }
        Ok(Self {
            max_seq: s,
            layer_inputs,
            pre_final_hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            final_hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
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
            sdpa_delta: dev.alloc_buffer(s * cfg.num_attention_heads * 4, Placement::Device)?,
            o_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            h_mid: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            down_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            dh: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_final: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_attn_out: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_qr: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_kr_f32: dev.alloc_buffer(s * kv_dim * 4, Placement::Device)?,
            d_v_f32: dev.alloc_buffer(s * kv_dim * 4, Placement::Device)?,
            d_kr_bf16: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_v_bf16: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_qn: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_kn: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_q: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_k: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_x_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            lora_u: dev.alloc_buffer(s * rank * 2, Placement::Device)?,
            lora_du: dev.alloc_buffer(s * rank * 2, Placement::Device)?,
            lora_delta: dev.alloc_buffer(s * max_proj * 2, Placement::Device)?,
            loss_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            logprob_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            norm_partial: dev.alloc_buffer(
                (cfg.num_hidden_layers * 14 * 64).max(4096) * 4,
                Placement::Host,
            )?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &CausalLmConfig,
        rank: usize,
        needed: usize,
    ) -> Result<()> {
        if needed > self.max_seq {
            let next = needed.next_power_of_two().max(64);
            *self = Self::allocate(dev, cfg, rank, next)?;
        }
        Ok(())
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        let li: usize = self.layer_inputs.iter().map(DeviceBuffer::len_bytes).sum();
        li + self.pre_final_hidden.len_bytes()
            + self.final_hidden.len_bytes()
            + self.x_norm.len_bytes()
            + self.q_raw.len_bytes()
            + self.q_normed.len_bytes()
            + self.q_rot.len_bytes()
            + self.k_raw.len_bytes()
            + self.k_normed.len_bytes()
            + self.k_rot.len_bytes()
            + self.v.len_bytes()
            + self.attn_out.len_bytes()
            + self.lse.len_bytes()
            + self.sdpa_delta.len_bytes()
            + self.o_out.len_bytes()
            + self.h_mid.len_bytes()
            + self.mlp_norm.len_bytes()
            + self.gate.len_bytes()
            + self.up.len_bytes()
            + self.mlp_act.len_bytes()
            + self.down_out.len_bytes()
            + self.dh.len_bytes()
            + self.d_final.len_bytes()
            + self.d_mlp_act.len_bytes()
            + self.d_gate.len_bytes()
            + self.d_up.len_bytes()
            + self.d_mlp_norm.len_bytes()
            + self.d_attn_out.len_bytes()
            + self.d_qr.len_bytes()
            + self.d_kr_f32.len_bytes()
            + self.d_v_f32.len_bytes()
            + self.d_kr_bf16.len_bytes()
            + self.d_v_bf16.len_bytes()
            + self.d_qn.len_bytes()
            + self.d_kn.len_bytes()
            + self.d_q.len_bytes()
            + self.d_k.len_bytes()
            + self.d_x_norm.len_bytes()
            + self.lora_u.len_bytes()
            + self.lora_du.len_bytes()
            + self.lora_delta.len_bytes()
            + self.loss_host.len_bytes()
            + self.logprob_host.len_bytes()
            + self.norm_partial.len_bytes()
    }
}

/// Generic dense Causal LM LoRA/QLoRA trainer supporting SFT, linear per-token RL/DPO backward,
/// zero-copy reference evaluation (`apply_lora = false`), snapshots, and atomic checkpointing.
pub struct CausalLoraTrainer<B: Backend> {
    pub(crate) model: Arc<CausalLmModel<B>>,
    pub(crate) config: CausalLoraConfig,
    pub(crate) layers: Vec<LayerLora<B>>,
    pub(crate) rope: RopeCache<B>,
    pub(crate) scratch: TrainScratch<B>,
    cce_scratch: CceScratch<B>,
    step: u64,
}

impl<B: Backend> std::fmt::Debug for CausalLoraTrainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalLoraTrainer")
            .field("rank", &self.config.rank)
            .field("alpha", &self.config.alpha)
            .field("trainable_params", &self.trainable_param_count())
            .field("optimizer_8bit", &self.config.optimizer_8bit)
            .field("step", &self.step)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CausalLoraTrainer<B> {
    /// Initializes a zero-PyTorch Causal LM LoRA trainer attached to `model` (zero duplicate
    /// base weights).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid config or GPU allocation failure.
    pub fn new(model: Arc<CausalLmModel<B>>, config: CausalLoraConfig) -> Result<Self> {
        let cfg = &model.config;
        config.validate(cfg.num_hidden_layers)?;

        let dev = model.dev.as_ref();
        let target_set: HashSet<LoraTarget> = config.targets.iter().copied().collect();
        let (l_start, l_end) = config.layer_range.unwrap_or((0, cfg.num_hidden_layers));
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let rank = config.rank;
        let opt8 = config.optimizer_8bit;
        let mut rng = SplitMix64::new(config.seed);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if l < l_start || l >= l_end {
                layers.push(LayerLora {
                    q: None,
                    k: None,
                    v: None,
                    o: None,
                    gate: None,
                    up: None,
                    down: None,
                });
                continue;
            }
            let alloc = |t: LoraTarget,
                         in_d: usize,
                         out_d: usize,
                         r: &mut SplitMix64|
             -> Result<Option<LoraParam<B>>> {
                if target_set.contains(&t) {
                    Ok(Some(LoraParam::allocate(
                        dev, l, t, in_d, out_d, rank, opt8, r,
                    )?))
                } else {
                    Ok(None)
                }
            };
            let q = alloc(LoraTarget::QProj, d, q_dim, &mut rng)?;
            let k = alloc(LoraTarget::KProj, d, kv_dim, &mut rng)?;
            let v = alloc(LoraTarget::VProj, d, kv_dim, &mut rng)?;
            let o = alloc(LoraTarget::OProj, q_dim, d, &mut rng)?;
            let gate = alloc(LoraTarget::GateProj, d, inter, &mut rng)?;
            let up = alloc(LoraTarget::UpProj, d, inter, &mut rng)?;
            let down = alloc(LoraTarget::DownProj, inter, d, &mut rng)?;
            layers.push(LayerLora {
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
            });
        }

        let rope = RopeCache::build(dev, cfg, 1024)?;
        let scratch = TrainScratch::allocate(dev, cfg, rank, 256)?;
        let cce_scratch = CceScratch::allocate(dev, config.cce_chunk_s, config.cce_chunk_v)?;

        Ok(Self {
            model,
            config,
            layers,
            rope,
            scratch,
            cce_scratch,
            step: 0,
        })
    }

    /// Total trainable FP32 LoRA parameters.
    #[must_use]
    pub fn trainable_param_count(&self) -> usize {
        self.layers
            .iter()
            .flat_map(LayerLora::iter)
            .map(LoraParam::param_count)
            .sum()
    }

    /// Additional GPU memory allocated by this trainer (LoRA + optimizer + activation checkpoints
    /// + `1.00 MiB` Apple CCE workspace), excluding frozen base model weights.
    #[must_use]
    pub fn trainer_memory_bytes(&self) -> usize {
        let lora_b: usize = self
            .layers
            .iter()
            .flat_map(LayerLora::iter)
            .map(LoraParam::memory_bytes)
            .sum();
        lora_b + self.scratch.memory_bytes() + self.cce_scratch.memory_bytes()
    }

    /// Completed optimizer steps.
    #[must_use]
    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Active LoRA configuration.
    #[must_use]
    pub const fn config(&self) -> &CausalLoraConfig {
        &self.config
    }

    /// Shared underlying frozen base Causal LM.
    #[must_use]
    pub const fn model(&self) -> &Arc<CausalLmModel<B>> {
        &self.model
    }

    /// Reads all accumulated FP32 LoRA gradients `(dA, dB)` keyed by `"layers.{l}.{sub}.{dA|dB}"`.
    ///
    /// # Errors
    ///
    /// Propagates GPU readback errors.
    pub fn read_lora_grads(&self) -> Result<BTreeMap<String, Vec<f32>>> {
        let mut out = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let k = p.key();
            out.insert(
                format!("{k}.dA"),
                self.read_f32_vec(&p.a_grad, p.rank * p.in_dim)?,
            );
            out.insert(
                format!("{k}.dB"),
                self.read_f32_vec(&p.b_grad, p.out_dim * p.rank)?,
            );
        }
        Ok(out)
    }

    /// Replaces the FP32 master and synced BF16 compute matrices for all LoRA parameters from a
    /// map keyed by `"layers.{l}.{sub}"` -> `(a_f32, b_f32)`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Weight`] on missing key or length mismatch.
    pub fn set_lora_weights(
        &mut self,
        weights: &BTreeMap<String, (Vec<f32>, Vec<f32>)>,
    ) -> Result<()> {
        let snap = LoraAdapterSnapshot {
            step: self.step,
            weights: weights.clone(),
        };
        self.restore_snapshot(&snap)
    }

    /// Zeros all FP32 LoRA gradient accumulators on GPU.
    ///
    /// # Errors
    ///
    /// Propagates GPU batch errors.
    pub fn zero_grad(&mut self) -> Result<()> {
        let dev = self.model.dev.as_ref();
        let mut batch = dev.begin_batch()?;
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            self.model
                .ops
                .zero_u32(&mut batch, p.a_grad.view(), p.rank * p.in_dim)?;
            self.model
                .ops
                .zero_u32(&mut batch, p.b_grad.view(), p.out_dim * p.rank)?;
        }
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Evaluates exact per-token target `logprobs` via Pass-1-only Apple CCE (`1.00 MiB` scratch).
    ///
    /// Pass `apply_lora = false` to evaluate the frozen reference policy $\pi_{\text{ref}}$ with
    /// zero extra model VRAM!
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid input or GPU execution errors.
    pub fn forward_logprobs(
        &mut self,
        ex: &CausalExample,
        apply_lora: bool,
    ) -> Result<CausalForwardOutput> {
        let mut outs = self.forward_logprobs_batch(&[ex], apply_lora)?;
        outs.pop().ok_or_else(|| {
            LmTrainError::InvalidInput("empty output from single-example forward".to_owned())
        })
    }

    /// Evaluates exact per-token target `logprobs` for a packed varlen micro-batch in ONE GPU
    /// command batch (block-diagonal causal SDPA + per-sequence RoPE resets + amortized `1.00 MiB`
    /// Pass-1 Apple CCE).
    ///
    /// Pass `apply_lora = false` to batch-score the frozen reference policy $\pi_{\text{ref}}$
    /// with zero extra model VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid input or GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn forward_logprobs_batch(
        &mut self,
        examples: &[&CausalExample],
        apply_lora: bool,
    ) -> Result<Vec<CausalForwardOutput>> {
        if examples.is_empty() {
            return Ok(Vec::new());
        }
        let mut total_s = 0_usize;
        let mut max_seq_len = 0_usize;
        let mut segs = Vec::with_capacity(examples.len());
        for &ex in examples {
            validate_causal_example(ex)?;
            let len = ex.seq_len();
            segs.push(PackedSeq {
                offset: total_s,
                len,
            });
            total_s += len;
            max_seq_len = max_seq_len.max(len);
        }

        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        self.rope.ensure_capacity(dev, cfg, max_seq_len)?;
        self.scratch
            .ensure_capacity(dev, cfg, self.config.rank, total_s)?;

        let mut ids_i32 = Vec::with_capacity(total_s);
        let mut pos_ids = Vec::with_capacity(total_s);
        let mut targets = Vec::with_capacity(total_s);
        for &ex in examples {
            ids_i32.extend(ex.input_ids.iter().map(|&id| id as i32));
            pos_ids.extend(0..ex.seq_len() as u32);
            targets.extend_from_slice(&ex.targets);
        }
        let ones = vec![1.0_f32; total_s];
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&targets)?;
        let wt_buf = dev.device_buffer_from_slice(&ones)?;

        let mut batch = dev.begin_batch()?;
        self.encode_full_forward(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            &segs,
            total_s,
            apply_lora,
            None,
        )?;

        let cce_params = CceParams {
            seq_len: total_s,
            vocab: cfg.vocab_size,
            hidden_dim: cfg.hidden_size,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: 0.0,
            temperature: 1.0,
        };
        self.model.ops.chunked_logprobs_fwd_bf16(
            &mut batch,
            &self.scratch.final_hidden,
            self.model.lm_head_weight(),
            &tgt_buf,
            &wt_buf,
            &self.scratch.loss_host,
            &self.scratch.logprob_host,
            &self.cce_scratch,
            &cce_params,
        )?;
        batch.commit_and_wait()?;

        let all_logprobs = read_f32_host::<B>(&self.scratch.logprob_host, total_s)?;
        let mut out = Vec::with_capacity(examples.len());
        for (&ex, seg) in examples.iter().zip(&segs) {
            let lp_slice = &all_logprobs[seg.offset..seg.offset + seg.len];
            let mut sup = 0_usize;
            let mut nll_sum = 0.0_f64;
            for (&t, &lp) in ex.targets.iter().zip(lp_slice) {
                if t != CCE_IGNORE_INDEX {
                    sup += 1;
                    nll_sum -= f64::from(lp);
                }
            }
            out.push(CausalForwardOutput {
                logprobs: lp_slice.to_vec(),
                mean_nll: nll_sum / (sup.max(1) as f64),
                supervised_tokens: sup,
            });
        }
        Ok(out)
    }

    /// Runs a full causal forward + `1.00 MiB` Apple CCE cross-entropy loss + L-layer checkpointed
    /// backward pass for one supervised SFT example in ONE GPU command batch, accumulating FP32
    /// gradients into all LoRA `a_grad` / `b_grad` buffers.
    ///
    /// Pass `loss_weight = 1.0 / total_supervised_tokens_in_batch as f32` for exact token-mean SFT.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on validation or GPU execution failure.
    pub fn forward_backward_sft(
        &mut self,
        ex: &CausalExample,
        loss_weight: f32,
    ) -> Result<CausalStepStats> {
        let mut stats = self.forward_backward_sft_batch(&[ex], loss_weight)?;
        stats.pop().ok_or_else(|| {
            LmTrainError::InvalidInput("empty stats from single-example SFT".to_owned())
        })
    }

    /// Runs a packed varlen micro-batch of supervised SFT examples in ONE GPU command batch with
    /// block-diagonal causal attention, per-sequence RoPE position resets, and amortized `1.00 MiB`
    /// Apple CCE over `[total_s, D]`.
    ///
    /// Mathematically equivalent to calling [`Self::forward_backward_sft`] on each example
    /// sequentially, while dramatically improving GEMM / CCE utilization on short sequences.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on validation or GPU execution failure.
    pub fn forward_backward_sft_batch(
        &mut self,
        examples: &[&CausalExample],
        loss_weight: f32,
    ) -> Result<Vec<CausalStepStats>> {
        if examples.is_empty() {
            return Ok(Vec::new());
        }
        let total_s: usize = examples.iter().map(|e| e.seq_len()).sum();
        let weights = vec![loss_weight; total_s];
        self.forward_backward_packed(examples, &weights, ReadoutLossMode::CrossEntropy)
    }

    /// Runs a full causal forward + `1.00 MiB` Apple CCE linear loss `sum_t coeffs[t] * log p_t`
    /// + L-layer checkpointed backward pass in ONE GPU command batch.
    ///
    /// Because `coeffs[t]` is the exact analytical derivative $\partial \mathcal{L} / \partial
    /// \log \pi_\theta(y_t)$, this single primitive drives **GRPO, RLOO, Dr. GRPO, DPO, GKD,
    /// SDFT, and arbitrary user-defined losses** at full 151k/262k vocabulary with zero `[S, V]`
    /// logit materialization!
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on validation or GPU execution failure.
    pub fn forward_backward_linear(
        &mut self,
        ex: &CausalExample,
        token_coeffs: &[f32],
    ) -> Result<CausalStepStats> {
        let mut stats = self.forward_backward_linear_batch(&[ex], &[token_coeffs])?;
        stats.pop().ok_or_else(|| {
            LmTrainError::InvalidInput("empty stats from single-example linear backward".to_owned())
        })
    }

    /// Runs a packed varlen micro-batch of linear per-token RL/DPO backward passes in ONE GPU
    /// command batch with block-diagonal causal attention and amortized `1.00 MiB` Apple CCE.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on validation or GPU execution failure.
    pub fn forward_backward_linear_batch(
        &mut self,
        examples: &[&CausalExample],
        token_coeffs: &[&[f32]],
    ) -> Result<Vec<CausalStepStats>> {
        if examples.is_empty() {
            return Ok(Vec::new());
        }
        if examples.len() != token_coeffs.len() {
            return Err(LmTrainError::InvalidInput(format!(
                "examples len ({}) != token_coeffs len ({})",
                examples.len(),
                token_coeffs.len()
            )));
        }
        let mut flat_weights = Vec::new();
        for (&ex, &coeffs) in examples.iter().zip(token_coeffs) {
            if coeffs.len() != ex.seq_len() {
                return Err(LmTrainError::InvalidInput(format!(
                    "token_coeffs len ({}) != seq_len ({})",
                    coeffs.len(),
                    ex.seq_len()
                )));
            }
            flat_weights.extend_from_slice(coeffs);
        }
        self.forward_backward_packed(examples, &flat_weights, ReadoutLossMode::Linear)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn forward_backward_packed(
        &mut self,
        examples: &[&CausalExample],
        row_weights: &[f32],
        mode: ReadoutLossMode,
    ) -> Result<Vec<CausalStepStats>> {
        let mut total_s = 0_usize;
        let mut max_seq_len = 0_usize;
        let mut segs = Vec::with_capacity(examples.len());
        for &ex in examples {
            validate_causal_example(ex)?;
            let len = ex.seq_len();
            segs.push(PackedSeq {
                offset: total_s,
                len,
            });
            total_s += len;
            max_seq_len = max_seq_len.max(len);
        }
        if row_weights.len() != total_s {
            return Err(LmTrainError::InvalidInput(format!(
                "row_weights len ({}) != packed total_s ({total_s})",
                row_weights.len()
            )));
        }

        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        let num_layers = cfg.num_hidden_layers;
        let min_lora_layer = self
            .layers
            .iter()
            .position(|ll| ll.iter().next().is_some())
            .unwrap_or(num_layers);

        self.rope.ensure_capacity(dev, cfg, max_seq_len)?;
        self.scratch
            .ensure_capacity(dev, cfg, self.config.rank, total_s)?;

        let mut ids_i32 = Vec::with_capacity(total_s);
        let mut pos_ids = Vec::with_capacity(total_s);
        let mut targets = Vec::with_capacity(total_s);
        for &ex in examples {
            ids_i32.extend(ex.input_ids.iter().map(|&id| id as i32));
            pos_ids.extend(0..ex.seq_len() as u32);
            targets.extend_from_slice(&ex.targets);
        }
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&targets)?;
        let wt_buf = dev.device_buffer_from_slice(row_weights)?;

        let neftune_buf =
            if self.config.neftune_noise_alpha > 0.0 && mode == ReadoutLossMode::CrossEntropy {
                let avg_len = (total_s as f64) / (examples.len().max(1) as f64);
                #[allow(clippy::cast_possible_truncation)]
                let mag = self.config.neftune_noise_alpha
                    / ((avg_len * (cfg.hidden_size as f64)).sqrt().max(1.0) as f32);
                let mut nrng = SplitMix64::new(
                    self.config
                        .seed
                        .wrapping_add(self.step.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_add(total_s as u64),
                );
                let n_elems = total_s * cfg.hidden_size;
                let mut noise = Vec::with_capacity(n_elems);
                for _ in 0..n_elems {
                    #[allow(clippy::cast_possible_truncation)]
                    let u = (nrng.next_f64() * 2.0 - 1.0) as f32;
                    noise.push(bf16::from_f32(u));
                }
                Some((dev.device_buffer_from_slice(&noise)?, mag))
            } else {
                None
            };

        let mut batch = dev.begin_batch()?;

        // 1. Full L-layer packed forward saving ONLY `layer_inputs[l]` checkpoints
        self.encode_full_forward(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            &segs,
            total_s,
            true,
            neftune_buf.as_ref().map(|(b, m)| (b.view(), *m)),
        )?;

        // 2. Apple CCE chunked LM-head loss + exact `d_final[total_s, D]` in 1.00 MiB scratch
        let cce_params = CceParams {
            seq_len: total_s,
            vocab: cfg.vocab_size,
            hidden_dim: cfg.hidden_size,
            mode,
            softcap: 0.0,
            temperature: 1.0,
        };
        self.model.ops.chunked_ce_bwd_bf16(
            &mut batch,
            &self.scratch.final_hidden,
            self.model.lm_head_weight(),
            &tgt_buf,
            &wt_buf,
            &self.scratch.d_final,
            None,
            &self.scratch.loss_host,
            &self.scratch.logprob_host,
            &self.cce_scratch,
            &cce_params,
        )?;

        // 3. Final RMSNorm backward -> `dh[total_s, D]`
        self.model.ops.rmsnorm_bwd_bf16(
            &mut batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.d_final.view(),
            self.scratch.dh.view(),
            total_s,
            cfg.hidden_size,
            true,
            cfg.rms_norm_eps,
            0.0,
        )?;
        batch.barrier()?;

        // 4. Reverse layer sweep with per-layer activation recomputation
        for l in (min_lora_layer..num_layers).rev() {
            self.encode_layer_backward(
                &mut batch,
                l,
                pos_buf.view(),
                &segs,
                total_s,
                l > min_lora_layer,
            )?;
        }

        batch.commit_and_wait()?;

        let losses = read_f32_host::<B>(&self.scratch.loss_host, total_s)?;
        let logprobs = read_f32_host::<B>(&self.scratch.logprob_host, total_s)?;
        let mut out = Vec::with_capacity(examples.len());
        for (&ex, seg) in examples.iter().zip(&segs) {
            let ls_slice = &losses[seg.offset..seg.offset + seg.len];
            let lp_slice = &logprobs[seg.offset..seg.offset + seg.len];
            let mut total_loss = 0.0_f64;
            let mut nll_sum = 0.0_f64;
            let mut sup = 0_usize;
            for ((&t, &ls), &lp) in ex.targets.iter().zip(ls_slice).zip(lp_slice) {
                if t != CCE_IGNORE_INDEX {
                    total_loss += f64::from(ls);
                    nll_sum -= f64::from(lp);
                    sup += 1;
                }
            }
            out.push(CausalStepStats {
                total_loss,
                mean_nll: nll_sum / (sup.max(1) as f64),
                supervised_tokens: sup,
                logprobs: lp_slice.to_vec(),
            });
        }
        Ok(out)
    }

    /// Computes global L2 gradient norm, applies gradient clipping, and runs fused FP32 or 8-bit
    /// block-quantized AdamW + LoRA+ + zero-grad + BF16 sync in ONE GPU command batch.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn optim_step(&mut self, lr: f32) -> Result<OptimStepStats> {
        let dev = self.model.dev.as_ref();
        let ops = &self.model.ops;

        // 1. Global L2 gradient norm squared across all LoRA A/B gradients
        let mut total_blocks = 0_usize;
        {
            let mut batch = dev.begin_batch()?;
            for p in self.layers.iter().flat_map(LayerLora::iter) {
                for (gbuf, count) in [
                    (&p.a_grad, p.rank * p.in_dim),
                    (&p.b_grad, p.out_dim * p.rank),
                ] {
                    let blocks = count.div_ceil(256).clamp(1, 64);
                    let dst = self
                        .scratch
                        .norm_partial
                        .slice(total_blocks * 4, blocks * 4)?;
                    ops.grad_norm_sq_f32(&mut batch, gbuf.view(), dst, count, blocks)?;
                    total_blocks += blocks;
                }
            }
            batch.commit_and_wait()?;
        }
        let partials = read_f32_host::<B>(&self.scratch.norm_partial, total_blocks)?;
        let norm_sq: f64 = partials.iter().map(|&v| f64::from(v)).sum();
        let grad_norm = norm_sq.sqrt() as f32;
        let grad_scale =
            if self.config.grad_clip_norm > 0.0 && grad_norm > self.config.grad_clip_norm {
                self.config.grad_clip_norm / grad_norm.max(1e-12)
            } else {
                1.0
            };

        // 2. Step AdamW (FP32 or 8-bit block-quantized) with LoRA+ B learning-rate multiplier
        self.step += 1;
        let step_i32 = i32::try_from(self.step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - self.config.beta1.powi(step_i32);
        let bc2 = 1.0 - self.config.beta2.powi(step_i32);
        let lr_b = lr * self.config.lora_plus_b_lr_ratio;

        let mut batch = dev.begin_batch()?;
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let a_params = AdamWStepParams {
                count: (p.rank * p.in_dim) as u32,
                lr,
                beta1: self.config.beta1,
                beta2: self.config.beta2,
                eps: self.config.eps,
                weight_decay: self.config.weight_decay,
                grad_scale,
                bc1,
                bc2,
                zero_grad: 1,
                sync_bf16: 1,
                _pad: 0,
            };
            let b_params = AdamWStepParams {
                count: (p.out_dim * p.rank) as u32,
                lr: lr_b,
                ..a_params
            };
            match &p.a_opt {
                AdamState::Fp32 { m, v } => ops.adamw_step_f32(
                    &mut batch,
                    p.a_f32.view(),
                    p.a_grad.view(),
                    m.view(),
                    v.view(),
                    p.a_bf16.view(),
                    &a_params,
                )?,
                AdamState::Q8 {
                    m_q8,
                    m_abs,
                    v_q8,
                    v_abs,
                } => ops.adamw_step_q8_f32(
                    &mut batch,
                    p.a_f32.view(),
                    p.a_grad.view(),
                    m_q8.view(),
                    m_abs.view(),
                    v_q8.view(),
                    v_abs.view(),
                    p.a_bf16.view(),
                    &a_params,
                )?,
            }
            match &p.b_opt {
                AdamState::Fp32 { m, v } => ops.adamw_step_f32(
                    &mut batch,
                    p.b_f32.view(),
                    p.b_grad.view(),
                    m.view(),
                    v.view(),
                    p.b_bf16.view(),
                    &b_params,
                )?,
                AdamState::Q8 {
                    m_q8,
                    m_abs,
                    v_q8,
                    v_abs,
                } => ops.adamw_step_q8_f32(
                    &mut batch,
                    p.b_f32.view(),
                    p.b_grad.view(),
                    m_q8.view(),
                    m_abs.view(),
                    v_q8.view(),
                    v_abs.view(),
                    p.b_bf16.view(),
                    &b_params,
                )?,
            }
        }
        batch.commit_and_wait()?;

        Ok(OptimStepStats {
            step: self.step,
            lr,
            grad_norm,
            grad_scale,
        })
    }

    /// Captures an in-memory host snapshot of all current FP32 LoRA adapter weights (`0` extra GPU
    /// VRAM) for later rollback or multi-policy comparison.
    ///
    /// # Errors
    ///
    /// Propagates GPU readback errors.
    pub fn snapshot(&self) -> Result<LoraAdapterSnapshot> {
        let mut weights = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let a = self.read_f32_vec(&p.a_f32, p.rank * p.in_dim)?;
            let b = self.read_f32_vec(&p.b_f32, p.out_dim * p.rank)?;
            weights.insert(p.key(), (a, b));
        }
        Ok(LoraAdapterSnapshot {
            step: self.step,
            weights,
        })
    }

    /// Restores LoRA adapter weights (both FP32 masters and BF16 compute buffers) from `snap`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Weight`] if the snapshot is missing any active adapter key or has
    /// mismatched tensor lengths.
    pub fn restore_snapshot(&mut self, snap: &LoraAdapterSnapshot) -> Result<()> {
        let dev = self.model.dev.as_ref();
        for p in self.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let key = p.key();
            let Some((a_f32, b_f32)) = snap.weights.get(&key) else {
                return Err(LmTrainError::Weight {
                    name: key,
                    reason: "snapshot missing adapter key".to_owned(),
                });
            };
            if a_f32.len() != p.rank * p.in_dim || b_f32.len() != p.out_dim * p.rank {
                return Err(LmTrainError::Weight {
                    name: key,
                    reason: "snapshot tensor length mismatch".to_owned(),
                });
            }
            let a_bf16: Vec<bf16> = a_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            let b_bf16: Vec<bf16> = b_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            p.a_f32 = dev.device_buffer_from_slice(a_f32)?;
            p.a_bf16 = dev.device_buffer_from_slice(&a_bf16)?;
            p.b_f32 = dev.device_buffer_from_slice(b_f32)?;
            p.b_bf16 = dev.device_buffer_from_slice(&b_bf16)?;
        }
        self.step = snap.step;
        Ok(())
    }

    /// Atomically persists the FULL resumable training state (`trainer_state.safetensors` +
    /// `state_meta.json`): FP32 master LoRA weights + complete FP32 or 8-bit AdamW optimizer
    /// states + step + epoch + data cursor + RNG state, verified by BLAKE3.
    ///
    /// # Errors
    ///
    /// Propagates GPU readback, serialization, or filesystem errors.
    pub fn save_state(
        &self,
        out_dir: &Path,
        epoch: usize,
        data_cursor: usize,
        rng_state: u64,
    ) -> Result<TrainingResumeMeta> {
        let mut raw: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let k = p.key();
            let a_n = p.rank * p.in_dim;
            let b_n = p.out_dim * p.rank;
            raw.insert(
                format!("{k}.a_f32"),
                (
                    StDtype::F32,
                    vec![p.rank, p.in_dim],
                    self.read_gpu_bytes(&p.a_f32, a_n * 4)?,
                ),
            );
            raw.insert(
                format!("{k}.b_f32"),
                (
                    StDtype::F32,
                    vec![p.out_dim, p.rank],
                    self.read_gpu_bytes(&p.b_f32, b_n * 4)?,
                ),
            );
            for (tag, opt, n) in [("a", &p.a_opt, a_n), ("b", &p.b_opt, b_n)] {
                match opt {
                    AdamState::Fp32 { m, v } => {
                        raw.insert(
                            format!("{k}.{tag}_m_f32"),
                            (StDtype::F32, vec![n], self.read_gpu_bytes(m, n * 4)?),
                        );
                        raw.insert(
                            format!("{k}.{tag}_v_f32"),
                            (StDtype::F32, vec![n], self.read_gpu_bytes(v, n * 4)?),
                        );
                    }
                    AdamState::Q8 {
                        m_q8,
                        m_abs,
                        v_q8,
                        v_abs,
                    } => {
                        let blocks = n.div_ceil(ADAMW_Q8_BLOCK_SIZE);
                        raw.insert(
                            format!("{k}.{tag}_m_q8"),
                            (StDtype::U8, vec![n], self.read_gpu_bytes(m_q8, n)?),
                        );
                        raw.insert(
                            format!("{k}.{tag}_m_abs"),
                            (
                                StDtype::F32,
                                vec![blocks],
                                self.read_gpu_bytes(m_abs, blocks * 4)?,
                            ),
                        );
                        raw.insert(
                            format!("{k}.{tag}_v_q8"),
                            (StDtype::U8, vec![n], self.read_gpu_bytes(v_q8, n)?),
                        );
                        raw.insert(
                            format!("{k}.{tag}_v_abs"),
                            (
                                StDtype::F32,
                                vec![blocks],
                                self.read_gpu_bytes(v_abs, blocks * 4)?,
                            ),
                        );
                    }
                }
            }
        }

        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (name, (dtype, shape, bytes)) in &raw {
            let v = TensorView::new(*dtype, shape.clone(), bytes).map_err(|e| {
                LmTrainError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.insert(name.clone(), v);
        }
        let st_bytes = safetensors::serialize(&views, None).map_err(|e| LmTrainError::Weight {
            name: "trainer_state.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let state_blake3 = blake3::hash(&st_bytes).to_hex().to_string();
        let meta = TrainingResumeMeta {
            schema: "tensa.train_state/1".to_owned(),
            step: self.step,
            epoch,
            data_cursor,
            rng_state,
            optimizer_8bit: self.config.optimizer_8bit,
            rank: self.config.rank,
            alpha: self.config.alpha,
            state_blake3,
        };
        let meta_bytes = serde_json::to_vec_pretty(&meta)?;
        write_atomic_dir(
            out_dir,
            &[
                ("trainer_state.safetensors", &st_bytes),
                ("state_meta.json", &meta_bytes),
            ],
        )?;
        Ok(meta)
    }

    /// Restores full resumable training state (LoRA masters + BF16 copies + FP32/8-bit AdamW
    /// states + step) from a directory written by [`Self::save_state`], verifying BLAKE3 integrity.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on missing files, checksum mismatch, or config incompatibility.
    #[allow(clippy::disallowed_methods, clippy::too_many_lines)]
    pub fn load_state(&mut self, ckpt_dir: &Path) -> Result<TrainingResumeMeta> {
        let meta_text = std::fs::read_to_string(ckpt_dir.join("state_meta.json"))?;
        let meta: TrainingResumeMeta = serde_json::from_str(&meta_text)?;
        if meta.schema != "tensa.train_state/1" {
            return Err(LmTrainError::Config(format!(
                "unsupported train state schema `{}`",
                meta.schema
            )));
        }
        if meta.optimizer_8bit != self.config.optimizer_8bit {
            return Err(LmTrainError::Config(format!(
                "checkpoint optimizer_8bit ({}) != active trainer ({})",
                meta.optimizer_8bit, self.config.optimizer_8bit
            )));
        }
        if meta.rank != self.config.rank {
            return Err(LmTrainError::Config(format!(
                "checkpoint rank ({}) != active trainer ({})",
                meta.rank, self.config.rank
            )));
        }
        let st_bytes = std::fs::read(ckpt_dir.join("trainer_state.safetensors"))?;
        let actual_hash = blake3::hash(&st_bytes).to_hex().to_string();
        if actual_hash != meta.state_blake3 {
            return Err(LmTrainError::Weight {
                name: "trainer_state.safetensors".to_owned(),
                reason: format!(
                    "BLAKE3 checksum mismatch: expected {}, got {actual_hash}",
                    meta.state_blake3
                ),
            });
        }
        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
            name: "trainer_state.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let dev = self.model.dev.as_ref();

        let load_f32 = |name: &str, expected_n: usize| -> Result<Vec<f32>> {
            let v = st.tensor(name).map_err(|e| LmTrainError::Weight {
                name: name.to_owned(),
                reason: e.to_string(),
            })?;
            if v.dtype() != StDtype::F32 || v.data().len() != expected_n * 4 {
                return Err(LmTrainError::Weight {
                    name: name.to_owned(),
                    reason: format!("expected {expected_n} f32 elements"),
                });
            }
            Ok(v.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        };
        let load_u8_padded = |name: &str, expected_n: usize| -> Result<Vec<u8>> {
            let v = st.tensor(name).map_err(|e| LmTrainError::Weight {
                name: name.to_owned(),
                reason: e.to_string(),
            })?;
            if v.dtype() != StDtype::U8 || v.data().len() != expected_n {
                return Err(LmTrainError::Weight {
                    name: name.to_owned(),
                    reason: format!("expected {expected_n} u8 elements"),
                });
            }
            let padded = expected_n.next_multiple_of(4);
            let mut buf = Vec::with_capacity(padded);
            buf.extend_from_slice(v.data());
            buf.resize(padded, 0);
            Ok(buf)
        };

        for p in self.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let k = p.key();
            let a_n = p.rank * p.in_dim;
            let b_n = p.out_dim * p.rank;
            let a_vals = load_f32(&format!("{k}.a_f32"), a_n)?;
            let b_vals = load_f32(&format!("{k}.b_f32"), b_n)?;
            let a_bf16: Vec<bf16> = a_vals.iter().map(|&x| bf16::from_f32(x)).collect();
            let b_bf16: Vec<bf16> = b_vals.iter().map(|&x| bf16::from_f32(x)).collect();
            p.a_f32 = dev.device_buffer_from_slice(&a_vals)?;
            p.a_bf16 = dev.device_buffer_from_slice(&a_bf16)?;
            p.b_f32 = dev.device_buffer_from_slice(&b_vals)?;
            p.b_bf16 = dev.device_buffer_from_slice(&b_bf16)?;

            for (tag, opt, n) in [("a", &mut p.a_opt, a_n), ("b", &mut p.b_opt, b_n)] {
                match opt {
                    AdamState::Fp32 { m, v } => {
                        *m = dev
                            .device_buffer_from_slice(&load_f32(&format!("{k}.{tag}_m_f32"), n)?)?;
                        *v = dev
                            .device_buffer_from_slice(&load_f32(&format!("{k}.{tag}_v_f32"), n)?)?;
                    }
                    AdamState::Q8 {
                        m_q8,
                        m_abs,
                        v_q8,
                        v_abs,
                    } => {
                        let blocks = n.div_ceil(ADAMW_Q8_BLOCK_SIZE);
                        *m_q8 = dev.device_buffer_from_slice(&load_u8_padded(
                            &format!("{k}.{tag}_m_q8"),
                            n,
                        )?)?;
                        *m_abs = dev.device_buffer_from_slice(&load_f32(
                            &format!("{k}.{tag}_m_abs"),
                            blocks,
                        )?)?;
                        *v_q8 = dev.device_buffer_from_slice(&load_u8_padded(
                            &format!("{k}.{tag}_v_q8"),
                            n,
                        )?)?;
                        *v_abs = dev.device_buffer_from_slice(&load_f32(
                            &format!("{k}.{tag}_v_abs"),
                            blocks,
                        )?)?;
                    }
                }
            }
        }
        self.step = meta.step;
        self.zero_grad()?;
        Ok(meta)
    }

    /// Exports trained LoRA adapters in standard HuggingFace PEFT + `tensa.artifact/1` format
    /// (`adapter_model.safetensors`, `adapter_config.json`, `manifest.json`) atomically.
    ///
    /// # Errors
    ///
    /// Propagates GPU readback, serialization, or filesystem errors.
    pub fn export_peft(&self, out_dir: &Path, prompt_digest: &str) -> Result<()> {
        let mut raw_tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let a_bytes = self.read_gpu_bytes(&p.a_bf16, p.rank * p.in_dim * 2)?;
            let b_bytes = self.read_gpu_bytes(&p.b_bf16, p.out_dim * p.rank * 2)?;
            let prefix = format!(
                "base_model.model.model.layers.{}.{}",
                p.layer,
                p.target.layer_subpath()
            );
            raw_tensors.insert(
                format!("{prefix}.lora_A.weight"),
                (vec![p.rank, p.in_dim], a_bytes),
            );
            raw_tensors.insert(
                format!("{prefix}.lora_B.weight"),
                (vec![p.out_dim, p.rank], b_bytes),
            );
        }

        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (name, (shape, bytes)) in &raw_tensors {
            let view = TensorView::new(StDtype::BF16, shape.clone(), bytes).map_err(|e| {
                LmTrainError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.insert(name.clone(), view);
        }
        let st_bytes = safetensors::serialize(&views, None).map_err(|e| LmTrainError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();

        let target_modules: Vec<&str> = self
            .config
            .targets
            .iter()
            .map(|t| t.peft_module_name())
            .collect();
        let base_model_path = self.model.source_dir().map(|p| p.display().to_string());
        let system_prompt = self
            .model
            .chat_template()
            .system_prompt()
            .map(str::to_owned);
        let mut adapter_cfg = serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.config.rank,
            "lora_alpha": self.config.alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": target_modules,
            "inference_mode": true,
        });
        if let (Some(obj), Some(base)) = (adapter_cfg.as_object_mut(), base_model_path.as_ref()) {
            obj.insert(
                "base_model_name_or_path".to_owned(),
                serde_json::Value::String(base.clone()),
            );
        }
        let mut manifest = serde_json::json!({
            "schema": "tensa.artifact/1",
            "kind": "causal_lm_lora_adapter",
            "model_type": self.model.config.model_type,
            "adapter_file": "adapter_model.safetensors",
            "adapter_blake3": blake3_hex,
            "prompt_sha256": prompt_digest,
            "rank": self.config.rank,
            "alpha": self.config.alpha,
            "layer_range": self.config.layer_range,
            "trainable_params": self.trainable_param_count(),
            "step": self.step,
        });
        if let Some(obj) = manifest.as_object_mut() {
            if let Some(base) = base_model_path {
                obj.insert("base_model".to_owned(), serde_json::Value::String(base));
            }
            if let Some(sys) = system_prompt {
                obj.insert("system_prompt".to_owned(), serde_json::Value::String(sys));
            }
        }

        let cfg_bytes = serde_json::to_vec_pretty(&adapter_cfg)?;
        let man_bytes = serde_json::to_vec_pretty(&manifest)?;
        write_atomic_dir(
            out_dir,
            &[
                ("adapter_model.safetensors", &st_bytes),
                ("adapter_config.json", &cfg_bytes),
                ("manifest.json", &man_bytes),
            ],
        )
    }

    /// Reads optional `(base_model, system_prompt)` metadata from an exported PEFT adapter
    /// directory (`manifest.json` and `adapter_config.json`).
    #[allow(clippy::disallowed_methods)]
    #[must_use]
    pub fn read_peft_metadata(adapter_dir: &Path) -> (Option<String>, Option<String>) {
        read_peft_adapter_metadata(adapter_dir)
    }

    /// Loads LoRA weights from a PEFT directory into FP32 masters and synced BF16 buffers.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on missing files, checksum mismatch, or shape mismatch.
    #[allow(clippy::disallowed_methods)]
    pub fn load_peft(&mut self, adapter_dir: &Path) -> Result<()> {
        let st_bytes = std::fs::read(adapter_dir.join("adapter_model.safetensors"))?;
        let manifest_path = adapter_dir.join("manifest.json");
        if manifest_path.is_file() {
            let m_text = std::fs::read_to_string(&manifest_path)?;
            let m_val: serde_json::Value = serde_json::from_str(&m_text)?;
            if let Some(expected) = m_val.get("adapter_blake3").and_then(|v| v.as_str()) {
                let actual = blake3::hash(&st_bytes).to_hex().to_string();
                if actual != expected {
                    return Err(LmTrainError::Weight {
                        name: "adapter_model.safetensors".to_owned(),
                        reason: format!(
                            "BLAKE3 checksum mismatch: expected {expected}, got {actual}"
                        ),
                    });
                }
            }
        }
        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let dev = self.model.dev.as_ref();
        for p in self.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let prefix = format!(
                "base_model.model.model.layers.{}.{}",
                p.layer,
                p.target.layer_subpath()
            );
            let a_bytes =
                decode_bf16_bytes(&st, &format!("{prefix}.lora_A.weight"), &[p.rank, p.in_dim])?;
            let b_bytes = decode_bf16_bytes(
                &st,
                &format!("{prefix}.lora_B.weight"),
                &[p.out_dim, p.rank],
            )?;
            let a_bf16: Vec<bf16> = a_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b))
                .collect();
            let b_bf16: Vec<bf16> = b_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b))
                .collect();
            let a_f32: Vec<f32> = a_bf16.iter().map(|v| v.to_f32()).collect();
            let b_f32: Vec<f32> = b_bf16.iter().map(|v| v.to_f32()).collect();
            p.a_f32 = dev.device_buffer_from_slice(&a_f32)?;
            p.a_bf16 = dev.device_buffer_from_slice(&a_bf16)?;
            p.b_f32 = dev.device_buffer_from_slice(&b_f32)?;
            p.b_bf16 = dev.device_buffer_from_slice(&b_bf16)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal GPU forward / recompute / backward encoders
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_full_forward(
        &self,
        batch: &mut B::Batch,
        ids_i32: B::View<'_>,
        pos_ids: B::View<'_>,
        segs: &[PackedSeq],
        s: usize,
        apply_lora: bool,
        neftune_noise: Option<(B::View<'_>, f32)>,
    ) -> Result<()> {
        let cfg = &self.model.config;
        let ops = &self.model.ops;
        let num_layers = cfg.num_hidden_layers;

        // 1. Token embeddings -> `layer_inputs[0]` (+ optional NEFTune uniform noise during SFT)
        ops.embed_lookup_bf16(
            batch,
            ids_i32,
            self.model.embed_tokens.view(),
            self.scratch.layer_inputs[0].view(),
            s,
            cfg.hidden_size,
            cfg.vocab_size,
            1.0,
        )?;
        batch.barrier()?;
        if let Some((noise_view, mag)) = neftune_noise {
            ops.add_scaled_bf16(
                batch,
                self.scratch.layer_inputs[0].view(),
                noise_view,
                self.scratch.layer_inputs[0].view(),
                mag,
                s * cfg.hidden_size,
            )?;
            batch.barrier()?;
        }

        // 2. Layers 0..L
        for l in 0..num_layers {
            let h_in = self.scratch.layer_inputs[l].view();
            let h_out = if l + 1 < num_layers {
                self.scratch.layer_inputs[l + 1].view()
            } else {
                self.scratch.pre_final_hidden.view()
            };
            self.encode_layer_forward(
                batch,
                l,
                h_in,
                Some(h_out),
                B::reborrow(pos_ids),
                segs,
                s,
                apply_lora,
            )?;
        }

        // 3. Final RMSNorm -> `final_hidden`
        ops.rmsnorm_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.final_hidden.view(),
            s,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_forward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        h_in: B::View<'_>,
        h_out: Option<B::View<'_>>,
        pos_ids: B::View<'_>,
        segs: &[PackedSeq],
        s: usize,
        apply_lora: bool,
    ) -> Result<()> {
        let ts = &self.scratch;
        let bufs = DecoderLayerBuffers {
            x_norm: &ts.x_norm,
            q_raw: &ts.q_raw,
            q_normed: &ts.q_normed,
            q_rot: &ts.q_rot,
            k_raw: &ts.k_raw,
            k_normed: &ts.k_normed,
            k_rot: &ts.k_rot,
            v: &ts.v,
            attn_out: &ts.attn_out,
            lse: &ts.lse,
            o_out: &ts.o_out,
            h_mid: &ts.h_mid,
            mlp_norm: &ts.mlp_norm,
            gate: &ts.gate,
            up: &ts.up,
            mlp_act: &ts.mlp_act,
            down_out: &ts.down_out,
            post_ffn_tmp: &ts.d_mlp_norm,
        };
        let lora_add = apply_lora.then(|| {
            self.layers[l].as_layer_lora_add(self.config.scale(), &ts.lora_u, &ts.lora_delta)
        });
        encode_decoder_layer_forward(
            &self.model,
            &self.model.layers[l],
            &self.rope,
            &bufs,
            lora_add.as_ref(),
            LayerAttnMode::Packed { segs },
            batch,
            h_in,
            h_out,
            pos_ids,
            s,
        )
    }

    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn encode_layer_backward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        pos_ids: B::View<'_>,
        segs: &[PackedSeq],
        s: usize,
        propagate_dh: bool,
    ) -> Result<()> {
        let cfg = &self.model.config;
        let ops = &self.model.ops;
        let layer = &self.model.layers[l];
        let lora = &self.layers[l];
        let ts = &self.scratch;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let scale = self.config.scale();

        // 1. Recompute layer `l` forward activations up to `mlp_act` (`h_out = None` skips unused
        //    `down_proj` + residual add).
        self.encode_layer_forward(
            batch,
            l,
            ts.layer_inputs[l].view(),
            None,
            B::reborrow(pos_ids),
            segs,
            s,
            true,
        )?;

        // 2. MLP backward: optional `post_feedforward_layernorm` -> `down_proj` -> `swiglu/geglu`
        //    -> `gate/up` -> `post_attention_layernorm`
        let dy_down = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.down_out.view(),
                post_ffn.view(),
                ts.dh.view(),
                ts.d_mlp_norm.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            ts.d_mlp_norm.view()
        } else {
            ts.dh.view()
        };
        layer.down_proj.backward_dx(
            ops,
            batch,
            B::reborrow(dy_down),
            ts.d_mlp_act.view(),
            s,
            d,
            inter,
            0.0,
        )?;
        batch.barrier()?;
        if let Some(ref lp) = lora.down {
            self.encode_lora_bwd(
                batch,
                ts.mlp_act.view(),
                dy_down,
                lp,
                ts.d_mlp_act.view(),
                s,
                scale,
            )?;
        }

        if cfg.use_geglu() {
            ops.geglu_bwd_bf16(
                batch,
                ts.gate.view(),
                ts.up.view(),
                ts.d_mlp_act.view(),
                ts.d_gate.view(),
                ts.d_up.view(),
                s * inter,
            )?;
        } else {
            ops.swiglu_bwd_bf16(
                batch,
                ts.gate.view(),
                ts.up.view(),
                ts.d_mlp_act.view(),
                ts.d_gate.view(),
                ts.d_up.view(),
                s * inter,
            )?;
        }
        batch.barrier()?;

        layer.gate_proj.backward_dx(
            ops,
            batch,
            ts.d_gate.view(),
            ts.d_mlp_norm.view(),
            s,
            inter,
            d,
            0.0,
        )?;
        batch.barrier()?;
        layer.up_proj.backward_dx(
            ops,
            batch,
            ts.d_up.view(),
            ts.d_mlp_norm.view(),
            s,
            inter,
            d,
            1.0,
        )?;
        batch.barrier()?;
        if let Some(ref lp) = lora.gate {
            self.encode_lora_bwd(
                batch,
                ts.mlp_norm.view(),
                ts.d_gate.view(),
                lp,
                ts.d_mlp_norm.view(),
                s,
                scale,
            )?;
        }
        if let Some(ref lp) = lora.up {
            self.encode_lora_bwd(
                batch,
                ts.mlp_norm.view(),
                ts.d_up.view(),
                lp,
                ts.d_mlp_norm.view(),
                s,
                scale,
            )?;
        }

        // Accumulate MLP branch gradient directly into `dh` (`dh_mid = dh + rmsnorm_bwd(h_mid,
        // ...)`)
        ops.rmsnorm_bwd_bf16(
            batch,
            ts.h_mid.view(),
            layer.post_attention_layernorm.view(),
            ts.d_mlp_norm.view(),
            ts.dh.view(),
            s,
            d,
            true,
            cfg.rms_norm_eps,
            1.0,
        )?;
        batch.barrier()?;

        // 3. Attention backward: optional `post_attention_subnorm` -> `o_proj` -> `sdpa_bwd` ->
        //    `rope_bwd` -> optional QK-norm bwd -> Q/K/V
        let dy_o = if let Some(ref post_attn) = layer.post_attention_subnorm {
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.o_out.view(),
                post_attn.view(),
                ts.dh.view(),
                ts.d_mlp_norm.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            ts.d_mlp_norm.view()
        } else {
            ts.dh.view()
        };
        layer.o_proj.backward_dx(
            ops,
            batch,
            B::reborrow(dy_o),
            ts.d_attn_out.view(),
            s,
            d,
            q_dim,
            0.0,
        )?;
        batch.barrier()?;
        if let Some(ref lp) = lora.o {
            self.encode_lora_bwd(
                batch,
                ts.attn_out.view(),
                dy_o,
                lp,
                ts.d_attn_out.view(),
                s,
                scale,
            )?;
        }

        let n_heads = cfg.num_attention_heads;
        for seg in segs {
            let sdpa_bwd_p = SdpaBwdParams {
                q_len: seg.len as u32,
                kv_len: seg.len as u32,
                n_heads: n_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                mask_mode: SdpaMaskMode::Causal as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale: cfg.attn_scale(),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            ops.sdpa_bwd_dq_lse_bf16(
                batch,
                ts.q_rot
                    .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.k_rot
                    .slice(seg.offset * kv_dim * 2, seg.len * kv_dim * 2)?,
                ts.v.slice(seg.offset * kv_dim * 2, seg.len * kv_dim * 2)?,
                ts.attn_out
                    .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.d_attn_out
                    .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.d_qr.slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.lse
                    .slice(seg.offset * n_heads * 4, seg.len * n_heads * 4)?,
                ts.sdpa_delta
                    .slice(seg.offset * n_heads * 4, seg.len * n_heads * 4)?,
                &sdpa_bwd_p,
            )?;
        }
        batch.barrier()?;
        for seg in segs {
            let sdpa_bwd_p = SdpaBwdParams {
                q_len: seg.len as u32,
                kv_len: seg.len as u32,
                n_heads: n_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                mask_mode: SdpaMaskMode::Causal as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale: cfg.attn_scale(),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            ops.sdpa_bwd_dkv_bf16(
                batch,
                ts.q_rot
                    .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.k_rot
                    .slice(seg.offset * kv_dim * 2, seg.len * kv_dim * 2)?,
                ts.v.slice(seg.offset * kv_dim * 2, seg.len * kv_dim * 2)?,
                ts.d_attn_out
                    .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.lse
                    .slice(seg.offset * n_heads * 4, seg.len * n_heads * 4)?,
                ts.sdpa_delta
                    .slice(seg.offset * n_heads * 4, seg.len * n_heads * 4)?,
                ts.d_kr_f32
                    .slice(seg.offset * kv_dim * 4, seg.len * kv_dim * 4)?,
                ts.d_v_f32
                    .slice(seg.offset * kv_dim * 4, seg.len * kv_dim * 4)?,
                &sdpa_bwd_p,
            )?;
        }
        batch.barrier()?;

        ops.f32_to_bf16(batch, ts.d_kr_f32.view(), ts.d_kr_bf16.view(), s * kv_dim)?;
        ops.f32_to_bf16(batch, ts.d_v_f32.view(), ts.d_v_bf16.view(), s * kv_dim)?;
        batch.barrier()?;

        ops.rope_bwd_bf16(
            batch,
            ts.d_qr.view(),
            B::reborrow(pos_ids),
            self.rope.cos.view(),
            self.rope.sin.view(),
            ts.d_qn.view(),
            s,
            cfg.num_attention_heads,
            cfg.head_dim,
        )?;
        ops.rope_bwd_bf16(
            batch,
            ts.d_kr_bf16.view(),
            pos_ids,
            self.rope.cos.view(),
            self.rope.sin.view(),
            ts.d_kn.view(),
            s,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )?;
        batch.barrier()?;

        let d_q_view = if let Some(ref qn) = layer.q_norm {
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.q_raw.view(),
                qn.view(),
                ts.d_qn.view(),
                ts.d_q.view(),
                s * cfg.num_attention_heads,
                cfg.head_dim,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            ts.d_q.view()
        } else {
            ts.d_qn.view()
        };
        let d_k_view = if let Some(ref kn) = layer.k_norm {
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.k_raw.view(),
                kn.view(),
                ts.d_kn.view(),
                ts.d_k.view(),
                s * cfg.num_key_value_heads,
                cfg.head_dim,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            ts.d_k.view()
        } else {
            ts.d_kn.view()
        };
        if layer.q_norm.is_some() || layer.k_norm.is_some() {
            batch.barrier()?;
        }

        // Accumulate d_x_norm from Q, K, V base + LoRA
        if propagate_dh {
            layer.q_proj.backward_dx(
                ops,
                batch,
                B::reborrow(d_q_view),
                ts.d_x_norm.view(),
                s,
                q_dim,
                d,
                0.0,
            )?;
            batch.barrier()?;
            layer.k_proj.backward_dx(
                ops,
                batch,
                B::reborrow(d_k_view),
                ts.d_x_norm.view(),
                s,
                kv_dim,
                d,
                1.0,
            )?;
            batch.barrier()?;
            layer.v_proj.backward_dx(
                ops,
                batch,
                ts.d_v_bf16.view(),
                ts.d_x_norm.view(),
                s,
                kv_dim,
                d,
                1.0,
            )?;
            batch.barrier()?;
        }
        if let Some(ref lp) = lora.q {
            self.encode_lora_bwd_opt_dx(
                batch,
                ts.x_norm.view(),
                d_q_view,
                lp,
                propagate_dh.then(|| ts.d_x_norm.view()),
                s,
                scale,
            )?;
        }
        if let Some(ref lp) = lora.k {
            self.encode_lora_bwd_opt_dx(
                batch,
                ts.x_norm.view(),
                d_k_view,
                lp,
                propagate_dh.then(|| ts.d_x_norm.view()),
                s,
                scale,
            )?;
        }
        if let Some(ref lp) = lora.v {
            self.encode_lora_bwd_opt_dx(
                batch,
                ts.x_norm.view(),
                ts.d_v_bf16.view(),
                lp,
                propagate_dh.then(|| ts.d_x_norm.view()),
                s,
                scale,
            )?;
        }

        if propagate_dh {
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.layer_inputs[l].view(),
                layer.input_layernorm.view(),
                ts.d_x_norm.view(),
                ts.dh.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                1.0,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lora_bwd(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dy: B::View<'_>,
        lp: &LoraParam<B>,
        dx: B::View<'_>,
        m: usize,
        scale: f32,
    ) -> Result<()> {
        self.encode_lora_bwd_opt_dx(batch, x, dy, lp, Some(dx), m, scale)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lora_bwd_opt_dx(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dy: B::View<'_>,
        lp: &LoraParam<B>,
        dx: Option<B::View<'_>>,
        m: usize,
        scale: f32,
    ) -> Result<()> {
        let ops = &self.model.ops;
        let is_cuda = self.model.is_cuda;
        let dummy = self.model.dummy_bias.view();
        // u[m, r] = x[m, in] @ A[r, in]^T
        ops.bf16_gemm_nt(
            batch,
            B::reborrow(x),
            lp.a_bf16.view(),
            None,
            dummy,
            self.scratch.lora_u.view(),
            m,
            lp.rank,
            lp.in_dim,
            is_cuda,
        )?;
        batch.barrier()?;
        // dB_f32[out, r] += scale * dy[m, out]^T @ u[m, r]
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dy),
            self.scratch.lora_u.view(),
            lp.b_grad.view(),
            lp.out_dim,
            m,
            lp.rank,
            scale,
            1.0,
            false,
        )?;
        // du[m, r] = scale * dy[m, out] @ B[out, r]
        ops.bf16_gemm_nn(
            batch,
            dy,
            lp.b_bf16.view(),
            self.scratch.lora_du.view(),
            m,
            lp.out_dim,
            lp.rank,
            scale,
            0.0,
            false,
        )?;
        batch.barrier()?;
        // dA_f32[r, in] += du[m, r]^T @ x[m, in]
        ops.bf16_gemm_tn_f32(
            batch,
            self.scratch.lora_du.view(),
            x,
            lp.a_grad.view(),
            lp.rank,
            m,
            lp.in_dim,
            1.0,
            1.0,
            false,
        )?;
        if let Some(dx_v) = dx {
            // dx[m, in] += du[m, r] @ A[r, in]
            ops.bf16_gemm_nn(
                batch,
                self.scratch.lora_du.view(),
                lp.a_bf16.view(),
                dx_v,
                m,
                lp.rank,
                lp.in_dim,
                1.0,
                1.0,
                false,
            )?;
        }
        batch.barrier()?;
        Ok(())
    }

    pub(crate) fn read_gpu_bytes(&self, buf: &B::Buffer, len_bytes: usize) -> Result<Vec<u8>> {
        if let Ok(slice) = buf.as_bytes() {
            return Ok(slice[..len_bytes].to_vec());
        }
        // Discrete CUDA fallback: copy via BF16 rows (2-byte aligned) into Placement::Host staging.
        let dev = self.model.dev.as_ref();
        let aligned_bf16 = len_bytes.div_ceil(2);
        let cols = aligned_bf16.min(4096);
        let rows = aligned_bf16.div_ceil(cols);
        let staging = dev.alloc_buffer(rows * cols * 2, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        if rows * cols == aligned_bf16 {
            self.model.ops.copy_rows_bf16(
                &mut batch,
                buf.view(),
                staging.view(),
                rows,
                cols,
                0,
                0,
            )?;
        } else {
            // Copy exact element count using 1 row of `aligned_bf16` (safe up to 2^31)
            self.model.ops.copy_rows_bf16(
                &mut batch,
                buf.view(),
                staging.view(),
                1,
                aligned_bf16,
                0,
                0,
            )?;
        }
        batch.commit_and_wait()?;
        Ok(staging.as_bytes()?[..len_bytes].to_vec())
    }

    pub(crate) fn read_f32_vec(&self, buf: &B::Buffer, count: usize) -> Result<Vec<f32>> {
        let bytes = self.read_gpu_bytes(buf, count * 4)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }
}

pub(crate) fn validate_causal_example(ex: &CausalExample) -> Result<()> {
    if ex.input_ids.len() < 2 {
        return Err(LmTrainError::InvalidInput(
            "CausalExample must have seq_len >= 2".to_owned(),
        ));
    }
    if ex.input_ids.len() != ex.targets.len() {
        return Err(LmTrainError::InvalidInput(format!(
            "CausalExample input_ids len ({}) != targets len ({})",
            ex.input_ids.len(),
            ex.targets.len()
        )));
    }
    Ok(())
}

pub(crate) fn read_f32_host<B: Backend>(buf: &B::Buffer, count: usize) -> Result<Vec<f32>> {
    let bytes = buf.as_bytes()?;
    if bytes.len() < count * 4 {
        return Err(LmTrainError::Config(format!(
            "host f32 buffer too small ({} < {})",
            bytes.len(),
            count * 4
        )));
    }
    Ok(bytes[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

/// Reads optional `(base_model, system_prompt)` metadata from an exported PEFT adapter
/// directory (`manifest.json` and `adapter_config.json`).
#[allow(clippy::disallowed_methods)]
#[must_use]
pub fn read_peft_adapter_metadata(adapter_dir: &Path) -> (Option<String>, Option<String>) {
    let mut base_model: Option<String> = None;
    let mut system_prompt: Option<String> = None;

    if let Ok(text) = std::fs::read_to_string(adapter_dir.join("manifest.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
    {
        base_model = val
            .get("base_model")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        system_prompt = val
            .get("system_prompt")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }

    if base_model.is_none()
        && let Ok(text) = std::fs::read_to_string(adapter_dir.join("adapter_config.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
    {
        base_model = val
            .get("base_model_name_or_path")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }

    (base_model, system_prompt)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod peft_meta_tests {
    use super::*;

    #[test]
    fn test_should_read_peft_adapter_metadata_from_manifest_and_config() {
        let dir = tempfile::tempdir().expect("tmp");
        std::fs::write(
            dir.path().join("manifest.json"),
            serde_json::json!({
                "base_model": "/models/qwen3-1.7b",
                "system_prompt": "Return strict JSON."
            })
            .to_string(),
        )
        .expect("write manifest");
        let (base, sys) = read_peft_adapter_metadata(dir.path());
        assert_eq!(base.as_deref(), Some("/models/qwen3-1.7b"));
        assert_eq!(sys.as_deref(), Some("Return strict JSON."));

        // Fallback to standard HF `adapter_config.json` (`base_model_name_or_path`) when
        // `manifest.json` is absent.
        let hf_dir = tempfile::tempdir().expect("tmp2");
        std::fs::write(
            hf_dir.path().join("adapter_config.json"),
            serde_json::json!({
                "r": 8,
                "lora_alpha": 16.0,
                "base_model_name_or_path": "Qwen/Qwen3-1.7B"
            })
            .to_string(),
        )
        .expect("write adapter_config");
        let (hf_base, hf_sys) = read_peft_adapter_metadata(hf_dir.path());
        assert_eq!(hf_base.as_deref(), Some("Qwen/Qwen3-1.7B"));
        assert_eq!(hf_sys, None);
    }
}

/// Deterministic SplitMix64 PRNG.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Creates a PRNG seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    /// Current internal state (persisted in [`TrainingResumeMeta::rng_state`]).
    #[must_use]
    pub const fn state(&self) -> u64 {
        self.0
    }

    /// Restores from a persisted internal state.
    #[must_use]
    pub const fn from_state(state: u64) -> Self {
        Self(state)
    }

    /// Next pseudo-random `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Next uniform float in `[0, 1)`.
    #[allow(clippy::cast_precision_loss)]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Deterministic Fisher-Yates shuffle.
    #[allow(clippy::cast_possible_truncation)]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_lora_target_presets_and_custom_lists() {
        assert_eq!(LoraTarget::parse_spec("all").unwrap().len(), 7);
        assert_eq!(
            LoraTarget::parse_spec("attn").unwrap(),
            LoraTarget::attention()
        );
        assert_eq!(LoraTarget::parse_spec("mlp").unwrap(), LoraTarget::mlp());
        assert_eq!(
            LoraTarget::parse_spec("q,v_proj,q_proj").unwrap(),
            vec![LoraTarget::QProj, LoraTarget::VProj]
        );
        assert!(LoraTarget::parse_spec("bogus").is_err());
    }
}
