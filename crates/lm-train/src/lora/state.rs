//! LoRA trainer configuration, adapter parameter buffers, RoPE cache, and reusable scratch state.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use half::bf16;
use serde::{Deserialize, Serialize};
use tensa_core::{
    Backend, DType, DeviceBuffer, DeviceKind, GemmDescriptor, GemmLayout, KernelEncoder, Placement,
};
use tensa_ops::ADAMW_Q8_BLOCK_SIZE;

use crate::{
    checkpointing::{CheckpointingMode, LayerSavedActivations},
    config::CausalLmConfig,
    data::CausalExample,
    decoder::{DecoderLayerBuffers, LayerLoraAdd, LoraProjRef},
    error::{LmTrainError, Result},
    fp8_delayed::Fp8TrainConfig,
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
    /// VRAM-adaptive activation checkpointing policy (`Auto`, `Off`, `Selective`, `EveryK(k)`,
    /// `Full`).
    #[serde(default)]
    pub checkpointing: CheckpointingMode,
    /// Enable whole-step CUDA Graph capture/replay on static-bucket CUDA runs (default `true`;
    /// set `false` or pass `--no-cuda-graph` to force eager kernel submission).
    #[serde(default = "default_cuda_graph_enabled")]
    pub cuda_graph: bool,
    /// Native Delayed-Scaling FP8 Tensor Core configuration for frozen BF16 base projections
    /// (default disabled; low-rank LoRA adapters and `embed_tokens`/`lm_head` stay in BF16/FP32).
    #[serde(default)]
    pub fp8: Fp8TrainConfig,
}

const fn default_cuda_graph_enabled() -> bool {
    true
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
            checkpointing: CheckpointingMode::Auto,
            cuda_graph: true,
            fp8: Fp8TrainConfig::default(),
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
        self.fp8.validate()?;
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
    pub a_bf16: Arc<B::Buffer>,
    pub a_grad: B::Buffer,
    pub(super) a_opt: AdamState<B>,
    pub b_f32: B::Buffer,
    pub b_bf16: Arc<B::Buffer>,
    pub b_grad: B::Buffer,
    pub(super) b_opt: AdamState<B>,
}

impl<B: Backend> LoraParam<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn allocate(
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
        let a_bf16 = Arc::new(dev.device_buffer_from_slice(&a_bf16_host)?);
        let a_grad = dev.alloc_zeroed_buffer(a_n * 4, Placement::Device)?;
        let a_opt = AdamState::allocate(dev, a_n, optimizer_8bit)?;

        // B initialized to exact zero -> model starts strictly identical to base weights!
        let b_f32 = dev.alloc_zeroed_buffer(b_n * 4, Placement::Device)?;
        let b_bf16 = Arc::new(dev.alloc_zeroed_buffer(b_n * 2, Placement::Device)?);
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

    pub(super) const fn param_count(&self) -> usize {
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

    pub(super) fn key(&self) -> String {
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
    pub(super) fn iter(&self) -> impl Iterator<Item = &LoraParam<B>> {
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

    pub(super) fn iter_mut(&mut self) -> impl Iterator<Item = &mut LoraParam<B>> {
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
            a_bf16: p.a_bf16.as_ref(),
            b_bf16: p.b_bf16.as_ref(),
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
    ) -> Result<bool> {
        if needed > self.max_seq {
            let next = needed.next_power_of_two().max(512);
            *self = Self::build(dev, cfg, next)?;
            return Ok(true);
        }
        Ok(false)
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
    pub(crate) max_seq: usize,
    pub(super) layer_inputs: Vec<B::Buffer>,
    pub(super) pre_final_hidden: B::Buffer,
    pub(super) final_hidden: B::Buffer,
    pub(super) x_norm: B::Buffer,
    pub(super) q_raw: B::Buffer,
    pub(super) q_normed: B::Buffer,
    pub(super) q_rot: B::Buffer,
    pub(super) k_raw: B::Buffer,
    pub(super) k_normed: B::Buffer,
    pub(super) k_rot: B::Buffer,
    pub(super) v: B::Buffer,
    pub(super) attn_out: B::Buffer,
    pub(super) lse: B::Buffer,
    pub(super) sdpa_delta: B::Buffer,
    pub(super) o_out: B::Buffer,
    pub(super) h_mid: B::Buffer,
    pub(super) mlp_norm: B::Buffer,
    pub(super) gate: B::Buffer,
    pub(super) up: B::Buffer,
    pub(super) mlp_act: B::Buffer,
    pub(super) down_out: B::Buffer,
    // Backward workspace
    pub(super) dh: B::Buffer,
    pub(super) d_final: B::Buffer,
    pub(super) d_mlp_act: B::Buffer,
    pub(super) d_gate: B::Buffer,
    pub(super) d_up: B::Buffer,
    pub(super) d_mlp_norm: B::Buffer,
    pub(super) d_attn_out: B::Buffer,
    pub(super) d_qr: B::Buffer,
    pub(super) d_kr_f32: B::Buffer,
    pub(super) d_v_f32: B::Buffer,
    pub(super) d_kr_bf16: B::Buffer,
    pub(super) d_v_bf16: B::Buffer,
    pub(super) d_qn: B::Buffer,
    pub(super) d_kn: B::Buffer,
    pub(super) d_q: B::Buffer,
    pub(super) d_k: B::Buffer,
    pub(super) d_x_norm: B::Buffer,
    // LoRA temporary buffers
    pub(crate) lora_u: B::Buffer,
    pub(super) lora_du: B::Buffer,
    pub(crate) lora_delta: B::Buffer,
    /// Optional reusable BF16 weight scratch (`<= 192 MiB`) for SM80+ CUDA Q4/Q8 streaming
    /// dequant -> `cuBLASLt` Tensor Core GEMM (`clade:DES-574`).
    pub(crate) dequant_w_scratch: Option<B::Buffer>,
    // Pre-allocated device input buffers (`max_seq * 4 B` each) for zero-alloc step graph replay
    pub(super) input_ids_dev: B::Buffer,
    pub(super) pos_ids_dev: B::Buffer,
    pub(super) targets_dev: B::Buffer,
    pub(super) row_weights_dev: B::Buffer,
    pub(super) cu_seqlens_dev: B::Buffer,
    // Per-layer saved activation caches controlled by `CheckpointingMode`
    pub(super) checkpointing: CheckpointingMode,
    pub(super) resolved_checkpointing: CheckpointingMode,
    pub(super) layer_caches: Vec<LayerSavedActivations<B>>,
    // Per-token loss & logprob host-readable buffers
    pub(super) loss_host: B::Buffer,
    pub(super) logprob_host: B::Buffer,
    // Global grad norm partial accumulator
    pub(super) norm_partial: B::Buffer,
    // Device-resident control/stats/step buffers for zero-sync guarded AdamW (`clade:DES-569`)
    pub(super) opt_stats_dev: B::Buffer,
    pub(super) opt_ctrl_dev: B::Buffer,
    pub(super) opt_step_dev: B::Buffer,
}

impl<B: Backend> TrainScratch<B> {
    /// Maximum single-layer BF16 dequantization scratch (`192 MiB`, covers up to 14B dense layers;
    /// larger models fall back automatically to zero-materialization `TC128`).
    const MAX_DEQUANT_SCRATCH_BYTES: usize = 192 * 1024 * 1024;

    /// Probes whether `dev` has a live `cuBLASLt` BF16 GEMM fast path at runtime (verifying both
    /// `cublaslt_enabled` and `libcublasLt.so` loadability without committing GPU work).
    fn probe_cublaslt_gemm_ready(dev: &B) -> bool {
        let caps = dev.caps();
        if caps.kind != DeviceKind::Cuda
            || !caps.compute_capability.is_some_and(|(maj, _)| maj >= 8)
        {
            return false;
        }
        let Ok(a) = dev.alloc_buffer(16 * 32 * 2, Placement::Device) else {
            return false;
        };
        let Ok(b) = dev.alloc_buffer(64 * 32 * 2, Placement::Device) else {
            return false;
        };
        let Ok(c) = dev.alloc_buffer(16 * 64 * 2, Placement::Device) else {
            return false;
        };
        let Ok(mut batch) = dev.begin_batch() else {
            return false;
        };
        batch
            .try_encode_gemm(
                a.view(),
                b.view(),
                None,
                c.view(),
                GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
                    m: 16,
                    n: 64,
                    k: 32,
                    alpha: 1.0,
                    beta: 1.0,
                },
            )
            .unwrap_or(false)
    }

    pub(super) fn allocate(
        dev: &B,
        cfg: &CausalLmConfig,
        rank: usize,
        max_seq: usize,
        has_quant_weights: bool,
        checkpointing: CheckpointingMode,
    ) -> Result<Self> {
        let s = max_seq.max(16);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let max_proj = d.max(q_dim).max(kv_dim).max(inter);
        let cublaslt_ready = Self::probe_cublaslt_gemm_ready(dev);
        // On SM80+ CUDA with live `cuBLASLt` and 8-aligned LoRA dimensions, `encode_lora_proj_add`
        // fuses `dst += scale * (u @ B^T)` directly into `cuBLASLt` for all `m >= 2` with
        // `m * out_dim * rank >= 32_768`; keep only `min(s * max_proj, max(max_proj, 4096)) * 2`
        // bytes (~22 KiB) for `m == 1` decode rollouts or tiny sub-threshold batches (saving
        // ~86 MiB at s=4096).
        let can_shrink_lora_delta = cublaslt_ready
            && rank >= 8
            && rank.is_multiple_of(8)
            && d >= 8
            && d.is_multiple_of(8)
            && q_dim >= 8
            && q_dim.is_multiple_of(8)
            && kv_dim >= 8
            && kv_dim.is_multiple_of(8)
            && inter >= 8
            && inter.is_multiple_of(8);
        let full_lora_delta_elems = s.saturating_mul(max_proj);
        let lora_delta_bytes = if can_shrink_lora_delta {
            max_proj
                .max(4096)
                .min(full_lora_delta_elems)
                .saturating_mul(2)
        } else {
            full_lora_delta_elems.saturating_mul(2)
        };
        let max_linear_bytes = q_dim
            .saturating_mul(d)
            .max(kv_dim.saturating_mul(d))
            .max(d.saturating_mul(q_dim))
            .max(inter.saturating_mul(d))
            .max(d.saturating_mul(inter))
            .saturating_mul(2);
        let dequant_w_scratch = if has_quant_weights
            && cublaslt_ready
            && max_linear_bytes > 0
            && max_linear_bytes <= Self::MAX_DEQUANT_SCRATCH_BYTES
        {
            Some(dev.alloc_buffer(max_linear_bytes, Placement::Device)?)
        } else {
            None
        };

        let mut layer_inputs = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layer_inputs.push(dev.alloc_buffer(s * d * 2, Placement::Device)?);
        }
        let input_placement = if dev.supports_whole_step_graph() {
            Placement::Device
        } else {
            Placement::Host
        };
        let resolved_checkpointing = checkpointing.resolve_for_device(dev, cfg, s, None);
        let layer_caches =
            LayerSavedActivations::allocate_layers(dev, cfg, s, resolved_checkpointing)?;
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
            lora_delta: dev.alloc_buffer(lora_delta_bytes, Placement::Device)?,
            dequant_w_scratch,
            input_ids_dev: dev.alloc_buffer(s * 4, input_placement)?,
            pos_ids_dev: dev.alloc_buffer(s * 4, input_placement)?,
            targets_dev: dev.alloc_buffer(s * 4, input_placement)?,
            row_weights_dev: dev.alloc_buffer(s * 4, input_placement)?,
            cu_seqlens_dev: dev.alloc_buffer((s + 1) * 4, input_placement)?,
            checkpointing,
            resolved_checkpointing,
            layer_caches,
            loss_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            logprob_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            norm_partial: dev.alloc_buffer(
                (cfg.num_hidden_layers * 14 * 64).max(4096) * 4,
                Placement::Host,
            )?,
            opt_stats_dev: dev.alloc_zeroed_buffer(8, Placement::Device)?,
            opt_ctrl_dev: dev.alloc_zeroed_buffer(20, Placement::Device)?,
            opt_step_dev: dev.alloc_zeroed_buffer(4, Placement::Device)?,
        })
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &CausalLmConfig,
        rank: usize,
        needed: usize,
    ) -> Result<bool> {
        if needed > self.max_seq {
            let next = needed.next_power_of_two().max(64);
            let mut next_scratch = Self::allocate(dev, cfg, rank, next, false, self.checkpointing)?;
            std::mem::swap(&mut self.opt_step_dev, &mut next_scratch.opt_step_dev);
            std::mem::swap(
                &mut self.dequant_w_scratch,
                &mut next_scratch.dequant_w_scratch,
            );
            *self = next_scratch;
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn shared_decoder_bufs(&self) -> DecoderLayerBuffers<'_, B> {
        DecoderLayerBuffers {
            x_norm: &self.x_norm,
            q_raw: &self.q_raw,
            q_normed: &self.q_normed,
            q_rot: &self.q_rot,
            k_raw: &self.k_raw,
            k_normed: &self.k_normed,
            k_rot: &self.k_rot,
            v: &self.v,
            attn_out: &self.attn_out,
            lse: &self.lse,
            o_out: &self.o_out,
            h_mid: &self.h_mid,
            mlp_norm: &self.mlp_norm,
            gate: &self.gate,
            up: &self.up,
            mlp_act: &self.mlp_act,
            down_out: &self.down_out,
            post_ffn_tmp: &self.d_mlp_norm,
            dequant_w_scratch: self.dequant_w_scratch.as_ref(),
        }
    }

    pub(super) fn layer_decoder_bufs(&self, l: usize) -> DecoderLayerBuffers<'_, B> {
        self.layer_caches[l].bind_buffers(self.shared_decoder_bufs())
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        let li: usize = self.layer_inputs.iter().map(DeviceBuffer::len_bytes).sum();
        let lc: usize = self
            .layer_caches
            .iter()
            .map(LayerSavedActivations::memory_bytes)
            .sum();
        li + lc
            + self.pre_final_hidden.len_bytes()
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
            + self
                .dequant_w_scratch
                .as_ref()
                .map_or(0, DeviceBuffer::len_bytes)
            + self.input_ids_dev.len_bytes()
            + self.pos_ids_dev.len_bytes()
            + self.targets_dev.len_bytes()
            + self.row_weights_dev.len_bytes()
            + self.cu_seqlens_dev.len_bytes()
            + self.loss_host.len_bytes()
            + self.logprob_host.len_bytes()
            + self.norm_partial.len_bytes()
            + self.opt_stats_dev.len_bytes()
            + self.opt_ctrl_dev.len_bytes()
            + self.opt_step_dev.len_bytes()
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
