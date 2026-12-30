//! Zero-PyTorch pure-Rust static 35-layer LoRA training engine for Gemma 4 Strands Decider v2
//! (`clade:DES-466`, Phase 2).
//!
//! Architecture & first-principles invariants:
//! - **Frozen BF16 base weights**: reused directly from [`StrandsDeciderModel`] with zero copies.
//! - **FP32 LoRA master weights + FP32 AdamW moments + FP32 gradient accumulators + synced BF16
//!   compute copies** (`A [r, in]`, `B [out, r]`, exact HuggingFace PEFT layout, zero transposes).
//! - **Exact last-token slicing at `first_kv_shared_layer`**:
//!   - Non-shared layers `0..first_shared`: activation-checkpointed (store `x_l [S, D]` only),
//!     recomputed layer-by-layer in a single static scratchpad during backward.
//!   - KV-shared layers `first_shared..num_layers`: run on `S_eff = 1` (last token only) with full
//!     forward activation caching (~2.4 MB total for all 20 E2B Double-Wide MLP layers -> **zero
//!     recomputation**!) and exact FP32 `dK_shared / dV_shared` gradient accumulation folded back
//!     into the two KV-anchor layers (`13` sliding, `14` full).
//! - **Single-command-batch execution**: each `forward_backward` encodes embedding, 35 forward
//!   layers, readout + softcap + loss backward, and 35 backward layers into ONE GPU command batch
//!   with zero mid-step CPU-GPU synchronizations.
//! - **Standard PEFT + `tensa.artifact/1` export**: writes `adapter_model.safetensors`,
//!   `adapter_config.json`, and `manifest.json` (BLAKE3 + `prompt_sha256`).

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
    AdamWStepParams, ReadoutCeBwdParams, ReadoutLossMode, SdpaBwdParams, SdpaMaskMode,
};

use crate::{
    codes::MAX_CODES,
    config::{Gemma4DeciderTextConfig, LayerAttentionType},
    error::{Result, StrandsDeciderError},
    kernels::StrandsDeciderBackend,
    model::{AttnProj, DeciderLayer, RopeCache, StrandsDeciderModel},
    params::{PrefixBidirSdpaParams, QkvNormRopeSplitParams},
    prompt::render_request,
    readout::code_probabilities,
    request::{DecideRequest, QuestionKind},
};

const GRAD_NORM_BLOCKS_PER_TENSOR: usize = 8;

/// Target linear projection for LoRA adaptation inside each Gemma 4 decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraTarget {
    /// Attention query projection (`self_attn.q_proj`).
    QProj,
    /// Attention key projection (`self_attn.k_proj`, non-KV-shared layers only).
    KProj,
    /// Attention value projection (`self_attn.v_proj`, non-KV-shared layers with `!k_eq_v` only).
    VProj,
    /// Attention output projection (`self_attn.o_proj`).
    OProj,
    /// MLP gate projection (`mlp.gate_proj`).
    GateProj,
    /// MLP up projection (`mlp.up_proj`).
    UpProj,
    /// MLP down projection (`mlp.down_proj`).
    DownProj,
}

impl LoraTarget {
    /// Returns all 7 standard attention + MLP LoRA targets.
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

    /// HuggingFace PEFT module suffix (`q_proj`, `k_proj`, ...).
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

    /// Submodule path inside `layers.{l}.{subpath}`.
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

fn default_lora_plus_b_lr_ratio() -> f32 {
    1.0
}

/// Configuration for [`LoraTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraConfig {
    /// LoRA rank `r` (`>= 1`, default `16`).
    pub rank: usize,
    /// LoRA scaling numerator `alpha` (`scale = alpha / rank`, default `32.0`).
    pub alpha: f32,
    /// Target linear projections to adapt.
    pub targets: Vec<LoraTarget>,
    /// Optional half-open `[start, end)` layer range (`None` = all layers `0..num_hidden_layers`).
    pub layer_range: Option<(usize, usize)>,
    /// Deterministic PRNG seed for Kaiming-uniform `A` initialization (`B` starts at `0`).
    pub seed: u64,
    /// Decoupled AdamW weight decay (default `0.01`).
    pub weight_decay: f32,
    /// AdamW `beta1` (default `0.9`).
    pub beta1: f32,
    /// AdamW `beta2` (default `0.999`).
    pub beta2: f32,
    /// AdamW `eps` (default `1e-8`).
    pub eps: f32,
    /// Global L2 gradient norm clipping threshold (`<= 0.0` disables clipping, default `1.0`).
    pub grad_clip_norm: f32,
    /// Squared-EMD loss weight for `ScoreEmd` examples (default `0.5`).
    pub emd_weight: f32,
    /// Sequences with `seq_len <= checkpoint_threshold_seq` cache all non-shared layer forward
    /// activations on GPU (zero recomputation; ~1.1 GiB at `S=1024` on E2B). Sequences longer than
    /// this threshold automatically fall back to per-layer gradient checkpointing. Set `0` to
    /// always use gradient checkpointing (default `1024`).
    pub checkpoint_threshold_seq: usize,
    /// LoRA+ learning-rate multiplier applied to `B` matrices relative to `A` (`lr_B = lr *
    /// ratio`, Hayou et al. ICML 2024; `1.0` = standard LoRA, `4.0..=8.0` = LoRA+ fast convergence
    /// at zero runtime compute overhead).
    #[serde(default = "default_lora_plus_b_lr_ratio")]
    pub lora_plus_b_lr_ratio: f32,
    /// Use block-wise 8-bit quantized AdamW (`BLOCK_SIZE = 256`, `3.94x` optimizer state memory
    /// compression: `i8` first moment + `u8` `sqrt(v)` second moment + per-block FP32 scales).
    #[serde(default)]
    pub optimizer_8bit: bool,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
            targets: LoraTarget::all(),
            layer_range: None,
            seed: 42,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            grad_clip_norm: 1.0,
            emd_weight: 0.5,
            checkpoint_threshold_seq: 1024,
            lora_plus_b_lr_ratio: 1.0,
            optimizer_8bit: false,
        }
    }
}

impl LoraConfig {
    /// Effective LoRA scaling multiplier `alpha / rank`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank.max(1) as f32)
    }

    fn validate(&self, num_layers: usize) -> Result<()> {
        if self.rank == 0 {
            return Err(StrandsDeciderError::Config(
                "LoRA rank must be >= 1".to_owned(),
            ));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(StrandsDeciderError::Config(format!(
                "LoRA alpha must be finite and > 0, got {}",
                self.alpha
            )));
        }
        if !self.lora_plus_b_lr_ratio.is_finite() || self.lora_plus_b_lr_ratio <= 0.0 {
            return Err(StrandsDeciderError::Config(format!(
                "lora_plus_b_lr_ratio must be finite and > 0, got {}",
                self.lora_plus_b_lr_ratio
            )));
        }
        if self.targets.is_empty() {
            return Err(StrandsDeciderError::Config(
                "LoRA targets must not be empty".to_owned(),
            ));
        }
        if let Some((start, end)) = self.layer_range
            && (start >= end || end > num_layers)
        {
            return Err(StrandsDeciderError::Config(format!(
                "invalid LoRA layer_range ({start}..{end}) for model with {num_layers} layers"
            )));
        }
        Ok(())
    }
}

/// Pre-tokenized single-question training or evaluation example for [`LoraTrainer`].
#[derive(Debug, Clone)]
pub struct LoraExample {
    /// State prefix token IDs (attended bidirectionally within `[0..state_ids.len())`).
    pub state_ids: Vec<u32>,
    /// Question suffix token IDs (attend over full `[0..state_ids.len() + question_ids.len())`).
    pub question_ids: Vec<u32>,
    /// Number of valid answer options `V` (`2..=255`).
    pub num_options: usize,
    /// Ground-truth target class index (`0..num_options`).
    pub target: usize,
    /// Loss mode (`CrossEntropy`, `Linear`, or `ScoreEmd`).
    pub loss_mode: ReadoutLossMode,
}

impl LoraExample {
    /// Renders a single-question [`DecideRequest`] into a pre-tokenized [`LoraExample`].
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if `request` does not contain exactly one question,
    /// contains images (text-only Phase 2), or `target >= num_options`.
    pub fn from_request<B: StrandsDeciderBackend>(
        model: &StrandsDeciderModel<B>,
        request: &DecideRequest,
        target: usize,
    ) -> Result<Self> {
        let rendered = render_request(
            request,
            model.tokenizer(),
            model.config().decision.max_length_validated,
        )?;
        if !rendered.images.is_empty() {
            return Err(StrandsDeciderError::InvalidRequest(
                "Phase 2 LoRA training currently supports text-only requests".to_owned(),
            ));
        }
        if rendered.questions.len() != 1 {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "LoraExample::from_request expects exactly 1 question, got {}",
                rendered.questions.len()
            )));
        }
        let q = &rendered.questions[0];
        let num_options = q.options.len();
        if target >= num_options {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "target index {target} out of range for {num_options} options"
            )));
        }
        let loss_mode = match q.kind {
            QuestionKind::Score => ReadoutLossMode::ScoreEmd,
            QuestionKind::Choice | QuestionKind::Noul => ReadoutLossMode::CrossEntropy,
        };
        Ok(Self {
            state_ids: rendered.state_ids,
            question_ids: q.question_ids.clone(),
            num_options,
            target,
            loss_mode,
        })
    }

    /// Total sequence length `state_ids.len() + question_ids.len()`.
    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.state_ids.len() + self.question_ids.len()
    }
}

/// Metrics returned by [`LoraTrainer::forward_backward`].
#[derive(Debug, Clone, Copy)]
pub struct LoraStepStats {
    /// Weighted loss value returned by `readout_ce_bwd_bf16`.
    pub loss: f32,
    /// Target log-probability `log p(target)`.
    pub logprob: f32,
    /// Predictive distribution entropy `H(p)` in nats.
    pub entropy: f32,
    /// Argmax predicted class index.
    pub predicted: usize,
    /// Whether `predicted == target`.
    pub correct: bool,
}

/// Output returned by [`LoraTrainer::forward_example`] (inference with active LoRA weights).
#[derive(Debug, Clone)]
pub struct LoraEvalOutput {
    /// Calibrated option probabilities summing to `1.0`.
    pub probs: Vec<f64>,
    /// Uncapped raw readout logits (`[num_options]`).
    pub raw_logits: Vec<f32>,
    /// Negative log-likelihood `-log(probs[target])`.
    pub nll: f64,
    /// Argmax predicted class index.
    pub predicted: usize,
    /// Whether `predicted == target`.
    pub correct: bool,
}

/// Metrics returned by [`LoraTrainer::optim_step`].
#[derive(Debug, Clone, Copy)]
pub struct OptimStepStats {
    /// Completed optimizer step counter (1-indexed).
    pub step: u64,
    /// Learning rate applied in this step.
    pub lr: f32,
    /// Pre-clipping global L2 gradient norm across all LoRA parameters.
    pub grad_norm: f32,
    /// Effective clipping multiplier applied (`<= 1.0`).
    pub grad_scale: f32,
}

enum AdamState<B: Backend> {
    Fp32 {
        m: B::Buffer,
        v: B::Buffer,
    },
    Q8 {
        m_q8: B::Buffer,
        m_absmax: B::Buffer,
        v_q8: B::Buffer,
        v_absmax: B::Buffer,
    },
}

impl<B: Backend> AdamState<B> {
    fn allocate(dev: &B, elems: usize, use_8bit: bool) -> Result<Self> {
        if use_8bit {
            let blocks = elems.div_ceil(tensa_ops::ADAMW_Q8_BLOCK_SIZE).max(1);
            Ok(Self::Q8 {
                m_q8: dev.alloc_zeroed_buffer(elems, Placement::Device)?,
                m_absmax: dev.alloc_zeroed_buffer(blocks * 4, Placement::Device)?,
                v_q8: dev.alloc_zeroed_buffer(elems, Placement::Device)?,
                v_absmax: dev.alloc_zeroed_buffer(blocks * 4, Placement::Device)?,
            })
        } else {
            Ok(Self::Fp32 {
                m: dev.alloc_zeroed_buffer(elems * 4, Placement::Device)?,
                v: dev.alloc_zeroed_buffer(elems * 4, Placement::Device)?,
            })
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Self::Fp32 { m, v } => m.len_bytes() + v.len_bytes(),
            Self::Q8 {
                m_q8,
                m_absmax,
                v_q8,
                v_absmax,
            } => m_q8.len_bytes() + m_absmax.len_bytes() + v_q8.len_bytes() + v_absmax.len_bytes(),
        }
    }

    fn encode_step(
        &self,
        train: &tensa_ops::SharedTrainOps<B>,
        batch: &mut B::Batch,
        p_f32: B::View<'_>,
        grad: B::View<'_>,
        p_bf16: B::View<'_>,
        params: &AdamWStepParams,
    ) -> Result<()> {
        match self {
            Self::Fp32 { m, v } => {
                train.adamw_step_f32(batch, p_f32, grad, m.view(), v.view(), p_bf16, params)?;
            }
            Self::Q8 {
                m_q8,
                m_absmax,
                v_q8,
                v_absmax,
            } => {
                train.adamw_step_q8_f32(
                    batch,
                    p_f32,
                    grad,
                    m_q8.view(),
                    m_absmax.view(),
                    v_q8.view(),
                    v_absmax.view(),
                    p_bf16,
                    params,
                )?;
            }
        }
        Ok(())
    }
}

struct LoraParam<B: Backend> {
    layer: usize,
    target: LoraTarget,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    a_f32: B::Buffer,
    a_grad: B::Buffer,
    a_opt: AdamState<B>,
    a_bf16: B::Buffer,
    b_f32: B::Buffer,
    b_grad: B::Buffer,
    b_opt: AdamState<B>,
    b_bf16: B::Buffer,
}

impl<B: Backend> LoraParam<B> {
    #[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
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
        let a_elems = rank * in_dim;
        let b_elems = out_dim * rank;
        let bound = (1.0_f64 / (in_dim as f64)).sqrt();
        let mut a_init = Vec::with_capacity(a_elems);
        let mut a_bf16_init = Vec::with_capacity(a_elems);
        for _ in 0..a_elems {
            let v = ((rng.next_f64() * 2.0 - 1.0) * bound) as f32;
            a_init.push(v);
            a_bf16_init.push(bf16::from_f32(v));
        }

        Ok(Self {
            layer,
            target,
            in_dim,
            out_dim,
            rank,
            a_f32: dev.device_buffer_from_slice(&a_init)?,
            a_grad: dev.alloc_zeroed_buffer(a_elems * 4, Placement::Device)?,
            a_opt: AdamState::allocate(dev, a_elems, optimizer_8bit)?,
            a_bf16: dev.device_buffer_from_slice(&a_bf16_init)?,
            b_f32: dev.alloc_zeroed_buffer(b_elems * 4, Placement::Device)?,
            b_grad: dev.alloc_zeroed_buffer(b_elems * 4, Placement::Device)?,
            b_opt: AdamState::allocate(dev, b_elems, optimizer_8bit)?,
            b_bf16: dev.alloc_zeroed_buffer(b_elems * 2, Placement::Device)?,
        })
    }

    const fn param_count(&self) -> usize {
        self.rank * self.in_dim + self.out_dim * self.rank
    }

    fn memory_bytes(&self) -> usize {
        self.a_f32.len_bytes()
            + self.a_grad.len_bytes()
            + self.a_opt.memory_bytes()
            + self.a_bf16.len_bytes()
            + self.b_f32.len_bytes()
            + self.b_grad.len_bytes()
            + self.b_opt.memory_bytes()
            + self.b_bf16.len_bytes()
    }
}

struct LayerLora<B: Backend> {
    q: Option<LoraParam<B>>,
    k: Option<LoraParam<B>>,
    v: Option<LoraParam<B>>,
    o: Option<LoraParam<B>>,
    gate: Option<LoraParam<B>>,
    up: Option<LoraParam<B>>,
    down: Option<LoraParam<B>>,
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
}

/// Full forward activation cache for one KV-shared layer (`M = 1`, ~121 KB/layer on E2B -> zero
/// recomputation in layers `first_shared..num_layers`).
struct SharedLayerCache<B: Backend> {
    h_in: B::Buffer,
    n1: B::Buffer,
    q_raw: B::Buffer,
    q: B::Buffer,
    attn_out: B::Buffer,
    o_raw: B::Buffer,
    h1: B::Buffer,
    n2: B::Buffer,
    gate_up: B::Buffer,
    ff_mid: B::Buffer,
    down_raw: B::Buffer,
    h2: B::Buffer,
    pg_raw: Option<B::Buffer>,
    pg_act: Option<B::Buffer>,
    p_proj: Option<B::Buffer>,
}

/// One sequence's slice inside a packed varlen micro-batch (`M_total = sum(seq_len)`).
#[derive(Debug, Clone, Copy)]
struct PackedSeq {
    row_offset: usize,
    seq_len: usize,
    state_len: usize,
}

impl<B: Backend> SharedLayerCache<B> {
    fn allocate(
        dev: &B,
        cap_batch: usize,
        d: usize,
        q_dim: usize,
        inter: usize,
        ple_dim: usize,
    ) -> Result<Self> {
        let (pg_raw, pg_act, p_proj) = if ple_dim > 0 {
            (
                Some(dev.alloc_buffer(cap_batch * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_batch * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            h_in: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            n1: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            q_raw: dev.alloc_buffer(cap_batch * q_dim * 2, Placement::Device)?,
            q: dev.alloc_buffer(cap_batch * q_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap_batch * q_dim * 2, Placement::Device)?,
            o_raw: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            h1: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            n2: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            gate_up: dev.alloc_buffer(cap_batch * inter * 2 * 2, Placement::Device)?,
            ff_mid: dev.alloc_buffer(cap_batch * inter * 2, Placement::Device)?,
            down_raw: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            h2: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            pg_raw,
            pg_act,
            p_proj,
        })
    }

    fn memory_bytes(&self) -> usize {
        let mut total = self.h_in.len_bytes()
            + self.n1.len_bytes()
            + self.q_raw.len_bytes()
            + self.q.len_bytes()
            + self.attn_out.len_bytes()
            + self.o_raw.len_bytes()
            + self.h1.len_bytes()
            + self.n2.len_bytes()
            + self.gate_up.len_bytes()
            + self.ff_mid.len_bytes()
            + self.down_raw.len_bytes()
            + self.h2.len_bytes();
        if let Some(b) = &self.pg_raw {
            total += b.len_bytes();
        }
        if let Some(b) = &self.pg_act {
            total += b.len_bytes();
        }
        if let Some(b) = &self.p_proj {
            total += b.len_bytes();
        }
        total
    }
}

/// Forward activations for one non-shared layer (`l < first_shared`), reused either as a single
/// recomputation scratchpad (`S > checkpoint_threshold_seq` / inference) or per-layer cache
/// (`S <= checkpoint_threshold_seq` -> zero recomputation!).
struct NsActs<B: Backend> {
    n1: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    o_raw: B::Buffer,
    h1: B::Buffer,
    n2: B::Buffer,
    gate_up: B::Buffer,
    ff_mid: B::Buffer,
    down_raw: B::Buffer,
    h2: B::Buffer,
    pg_raw: Option<B::Buffer>,
    pg_act: Option<B::Buffer>,
    p_proj: Option<B::Buffer>,
}

impl<B: Backend> NsActs<B> {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        dev: &B,
        cap_seq: usize,
        d: usize,
        q_dim: usize,
        kv_dim: usize,
        qkv_dim: usize,
        inter: usize,
        ple_dim: usize,
    ) -> Result<Self> {
        let (pg_raw, pg_act, p_proj) = if ple_dim > 0 {
            (
                Some(dev.alloc_buffer(cap_seq * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_seq * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            n1: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            qkv: dev.alloc_buffer(cap_seq * qkv_dim * 2, Placement::Device)?,
            q: dev.alloc_buffer(cap_seq * q_dim * 2, Placement::Device)?,
            k: dev.alloc_buffer((cap_seq * kv_dim).max(16) * 2, Placement::Device)?,
            v: dev.alloc_buffer((cap_seq * kv_dim).max(16) * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap_seq * q_dim * 2, Placement::Device)?,
            o_raw: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            h1: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            n2: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            gate_up: dev.alloc_buffer(cap_seq * inter * 2 * 2, Placement::Device)?,
            ff_mid: dev.alloc_buffer(cap_seq * inter * 2, Placement::Device)?,
            down_raw: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            h2: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            pg_raw,
            pg_act,
            p_proj,
        })
    }

    fn memory_bytes(&self) -> usize {
        let mut total = self.n1.len_bytes()
            + self.qkv.len_bytes()
            + self.q.len_bytes()
            + self.k.len_bytes()
            + self.v.len_bytes()
            + self.attn_out.len_bytes()
            + self.o_raw.len_bytes()
            + self.h1.len_bytes()
            + self.n2.len_bytes()
            + self.gate_up.len_bytes()
            + self.ff_mid.len_bytes()
            + self.down_raw.len_bytes()
            + self.h2.len_bytes();
        for b in [&self.pg_raw, &self.pg_act, &self.p_proj]
            .into_iter()
            .flatten()
        {
            total += b.len_bytes();
        }
        total
    }
}

/// Static, monotonically-grown GPU activation & gradient workspace for [`LoraTrainer`].
struct LoraTrainScratch<B: Backend> {
    cap_seq: usize,
    cap_batch: usize,
    // Checkpointed inputs for non-shared layers `0..first_shared` + output entering slice
    layer_inputs: Vec<B::Buffer>,
    post_ns_hidden: B::Buffer,
    // Shared KV anchors (produced by anchor layers, read by all shared layers)
    shared_sl_k: B::Buffer,
    shared_sl_v: B::Buffer,
    shared_fl_k: B::Buffer,
    shared_fl_v: B::Buffer,
    // PLE constant per-layer tensors
    ple_tok: Option<B::Buffer>,
    ple_ctx: Option<B::Buffer>,
    ple_layer_major: Option<B::Buffer>,
    ple_sliced: Option<B::Buffer>,
    // Single-layer non-shared forward / recompute scratchpad + optional per-layer zero-recompute
    // cache (allocated lazily when `need_kv_grads && seq_len <= checkpoint_threshold_seq`)
    ns_scratch: NsActs<B>,
    ns_caches: Vec<NsActs<B>>,
    ns_cache_cap_seq: usize,
    tmp_d: B::Buffer,
    // Full activation cache for shared layers `first_shared..num_layers` (`M = batch_size`)
    shared_caches: Vec<SharedLayerCache<B>>,
    pre_final_hidden: B::Buffer,
    final_hidden: B::Buffer,
    logits_raw: B::Buffer,
    // Backward scratchpad
    dh_full: B::Buffer,
    dh_sliced: B::Buffer,
    d_logits_raw: B::Buffer,
    d_final_hidden: B::Buffer,
    d_tmp_d: B::Buffer,
    d_n: B::Buffer,
    d_attn_out: B::Buffer,
    d_q: B::Buffer,
    d_q_normed: B::Buffer,
    d_q_raw: B::Buffer,
    d_qkv: B::Buffer,
    sub_buf: B::Buffer,
    lora_u: B::Buffer,
    lora_du: B::Buffer,
    d_gate_up: B::Buffer,
    d_ff_mid: B::Buffer,
    d_pg_act: Option<B::Buffer>,
    d_pg_raw: Option<B::Buffer>,
    // SDPA FP32 backward buffers
    lse_f32: B::Buffer,
    delta_f32: B::Buffer,
    dk_tmp_f32: B::Buffer,
    dv_tmp_f32: B::Buffer,
    dk_shared_sl_f32: B::Buffer,
    dv_shared_sl_f32: B::Buffer,
    dk_shared_fl_f32: B::Buffer,
    dv_shared_fl_f32: B::Buffer,
    // Host-visible tiny readout / scalar buffers
    loss_host: B::Buffer,
    logprob_host: B::Buffer,
    entropy_host: B::Buffer,
    logits_host: B::Buffer,
    grad_norm_host: B::Buffer,
}

impl<B: Backend> LoraTrainScratch<B> {
    fn allocate(
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        rank: usize,
        cap_seq: usize,
        cap_batch: usize,
    ) -> Result<Self> {
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let n_heads = tc.num_attention_heads;
        let fl_kv_h = tc
            .num_global_key_value_heads
            .unwrap_or(tc.num_key_value_heads);
        let max_q_dim = (n_heads * tc.head_dim).max(n_heads * tc.global_head_dim);
        let max_kv_dim = (tc.num_key_value_heads * tc.head_dim).max(fl_kv_h * tc.global_head_dim);
        let max_qkv_dim = (n_heads * tc.head_dim + 2 * tc.num_key_value_heads * tc.head_dim)
            .max(n_heads * tc.global_head_dim + 2 * fl_kv_h * tc.global_head_dim);

        let max_inter_ns = (0..first_shared.max(1))
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let max_inter_sh = (first_shared..num_layers)
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let eff_rows = cap_seq.max(cap_batch);
        let mlp_elems = (cap_seq * max_inter_ns).max(cap_batch * max_inter_sh);
        let sub_elems =
            (cap_seq * max_q_dim.max(max_inter_ns)).max(cap_batch * max_q_dim.max(max_inter_sh));

        let mut layer_inputs = Vec::with_capacity(first_shared);
        for _ in 0..first_shared {
            layer_inputs.push(dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?);
        }

        let mut shared_caches = Vec::with_capacity(num_layers.saturating_sub(first_shared));
        for l in first_shared..num_layers {
            let (hd, _, _) = tc.layer_attn_dims(l);
            let q_dim = n_heads * hd;
            let inter = tc.layer_intermediate_size(l);
            shared_caches.push(SharedLayerCache::allocate(
                dev, cap_batch, d, q_dim, inter, ple_dim,
            )?);
        }

        let (ple_tok, ple_ctx, ple_layer_major, ple_sliced, d_pg_act, d_pg_raw) = if ple_dim > 0 {
            let ple_total = cap_seq * num_layers * ple_dim;
            (
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(num_layers * cap_batch * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(eff_rows * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(eff_rows * ple_dim * 2, Placement::Device)?),
            )
        } else {
            (None, None, None, None, None, None)
        };

        let ns_scratch = NsActs::allocate(
            dev,
            cap_seq,
            d,
            max_q_dim,
            max_kv_dim,
            max_qkv_dim,
            max_inter_ns,
            ple_dim,
        )?;
        let sl_kv_elems = (cap_seq * tc.num_key_value_heads * tc.head_dim).max(16);
        let fl_kv_elems = (cap_seq * fl_kv_h * tc.global_head_dim).max(16);

        Ok(Self {
            cap_seq,
            cap_batch,
            layer_inputs,
            post_ns_hidden: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            shared_sl_k: dev.alloc_buffer(sl_kv_elems * 2, Placement::Device)?,
            shared_sl_v: dev.alloc_buffer(sl_kv_elems * 2, Placement::Device)?,
            shared_fl_k: dev.alloc_buffer(fl_kv_elems * 2, Placement::Device)?,
            shared_fl_v: dev.alloc_buffer(fl_kv_elems * 2, Placement::Device)?,
            ple_tok,
            ple_ctx,
            ple_layer_major,
            ple_sliced,
            ns_scratch,
            ns_caches: Vec::new(),
            ns_cache_cap_seq: 0,
            tmp_d: dev.alloc_buffer(eff_rows * d * 2, Placement::Device)?,
            shared_caches,
            pre_final_hidden: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            final_hidden: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            logits_raw: dev.alloc_buffer(cap_batch * MAX_CODES * 2, Placement::Device)?,
            dh_full: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            dh_sliced: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            d_logits_raw: dev.alloc_buffer(cap_batch * MAX_CODES * 2, Placement::Device)?,
            d_final_hidden: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            d_tmp_d: dev.alloc_buffer(eff_rows * d * 2, Placement::Device)?,
            d_n: dev.alloc_buffer(eff_rows * d * 2, Placement::Device)?,
            d_attn_out: dev.alloc_buffer(eff_rows * max_q_dim * 2, Placement::Device)?,
            d_q: dev.alloc_buffer(eff_rows * max_q_dim * 2, Placement::Device)?,
            d_q_normed: dev.alloc_buffer(cap_batch * max_q_dim * 2, Placement::Device)?,
            d_q_raw: dev.alloc_buffer(cap_batch * max_q_dim * 2, Placement::Device)?,
            d_qkv: dev.alloc_buffer(cap_seq * max_qkv_dim * 2, Placement::Device)?,
            sub_buf: dev.alloc_buffer(sub_elems * 2, Placement::Device)?,
            lora_u: dev.alloc_buffer((eff_rows * rank).max(16) * 2, Placement::Device)?,
            lora_du: dev.alloc_buffer((eff_rows * rank).max(16) * 2, Placement::Device)?,
            d_gate_up: dev.alloc_buffer(mlp_elems * 2 * 2, Placement::Device)?,
            d_ff_mid: dev.alloc_buffer(mlp_elems * 2, Placement::Device)?,
            d_pg_act,
            d_pg_raw,
            lse_f32: dev.alloc_buffer((eff_rows * n_heads).max(16) * 4, Placement::Device)?,
            delta_f32: dev.alloc_buffer((eff_rows * n_heads).max(16) * 4, Placement::Device)?,
            dk_tmp_f32: dev.alloc_buffer((cap_seq * max_kv_dim).max(16) * 4, Placement::Device)?,
            dv_tmp_f32: dev.alloc_buffer((cap_seq * max_kv_dim).max(16) * 4, Placement::Device)?,
            dk_shared_sl_f32: dev.alloc_buffer(sl_kv_elems * 4, Placement::Device)?,
            dv_shared_sl_f32: dev.alloc_buffer(sl_kv_elems * 4, Placement::Device)?,
            dk_shared_fl_f32: dev.alloc_buffer(fl_kv_elems * 4, Placement::Device)?,
            dv_shared_fl_f32: dev.alloc_buffer(fl_kv_elems * 4, Placement::Device)?,
            loss_host: dev.alloc_buffer((cap_batch * 4).max(16), Placement::Host)?,
            logprob_host: dev.alloc_buffer((cap_batch * 4).max(16), Placement::Host)?,
            entropy_host: dev.alloc_buffer((cap_batch * 4).max(16), Placement::Host)?,
            logits_host: dev.alloc_buffer(cap_batch * MAX_CODES * 2, Placement::Host)?,
            grad_norm_host: dev.alloc_buffer(
                (num_layers * 14 * GRAD_NORM_BLOCKS_PER_TENSOR).max(64) * 4,
                Placement::Host,
            )?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        rank: usize,
        need_seq: usize,
        need_batch: usize,
    ) -> Result<()> {
        if need_seq <= self.cap_seq && need_batch <= self.cap_batch {
            return Ok(());
        }
        let next_seq = need_seq.max(self.cap_seq).next_power_of_two().max(512);
        let next_batch = need_batch.max(self.cap_batch).next_power_of_two().max(16);
        *self = Self::allocate(dev, tc, rank, next_seq, next_batch)?;
        Ok(())
    }

    fn ensure_ns_cache(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        need_seq: usize,
        max_cache_seq: usize,
    ) -> Result<()> {
        let first_shared = tc.first_kv_shared_layer();
        if first_shared == 0
            || (self.ns_caches.len() == first_shared && need_seq <= self.ns_cache_cap_seq)
        {
            return Ok(());
        }
        let cap = need_seq
            .next_power_of_two()
            .min(max_cache_seq)
            .max(need_seq);
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let ple_dim = tc.hidden_size_per_layer_input;
        let mut caches = Vec::with_capacity(first_shared);
        for l in 0..first_shared {
            let (hd, kv_h, k_eq_v) = tc.layer_attn_dims(l);
            let q_dim = n_heads * hd;
            let kv_dim = kv_h * hd;
            let qkv_dim = q_dim + if k_eq_v { kv_dim } else { 2 * kv_dim };
            let inter = tc.layer_intermediate_size(l);
            // Anchor layers already persist K/V in `shared_{sl,fl}_{k,v}`, so skip duplicating
            // them.
            let alloc_kv_dim = if tc.stores_shared_kv(l) { 0 } else { kv_dim };
            caches.push(NsActs::allocate(
                dev,
                cap,
                d,
                q_dim,
                alloc_kv_dim,
                qkv_dim,
                inter,
                ple_dim,
            )?);
        }
        self.ns_caches = caches;
        self.ns_cache_cap_seq = cap;
        Ok(())
    }

    fn memory_bytes(&self) -> usize {
        let mut total: usize = self.layer_inputs.iter().map(DeviceBuffer::len_bytes).sum();
        total += self.ns_scratch.memory_bytes();
        total += self
            .ns_caches
            .iter()
            .map(NsActs::memory_bytes)
            .sum::<usize>();
        total += self
            .shared_caches
            .iter()
            .map(SharedLayerCache::memory_bytes)
            .sum::<usize>();
        for buf in [
            &self.post_ns_hidden,
            &self.shared_sl_k,
            &self.shared_sl_v,
            &self.shared_fl_k,
            &self.shared_fl_v,
            &self.tmp_d,
            &self.pre_final_hidden,
            &self.final_hidden,
            &self.logits_raw,
            &self.dh_full,
            &self.dh_sliced,
            &self.d_logits_raw,
            &self.d_final_hidden,
            &self.d_tmp_d,
            &self.d_n,
            &self.d_attn_out,
            &self.d_q,
            &self.d_q_normed,
            &self.d_q_raw,
            &self.d_qkv,
            &self.sub_buf,
            &self.lora_u,
            &self.lora_du,
            &self.d_gate_up,
            &self.d_ff_mid,
            &self.lse_f32,
            &self.delta_f32,
            &self.dk_tmp_f32,
            &self.dv_tmp_f32,
            &self.dk_shared_sl_f32,
            &self.dv_shared_sl_f32,
            &self.dk_shared_fl_f32,
            &self.dv_shared_fl_f32,
            &self.loss_host,
            &self.logprob_host,
            &self.entropy_host,
            &self.logits_host,
            &self.grad_norm_host,
        ] {
            total += buf.len_bytes();
        }
        for b in [
            &self.ple_tok,
            &self.ple_ctx,
            &self.ple_layer_major,
            &self.ple_sliced,
            &self.d_pg_act,
            &self.d_pg_raw,
        ]
        .into_iter()
        .flatten()
        {
            total += b.len_bytes();
        }
        total
    }
}

/// Pure-Rust static 35-layer LoRA trainer attached to a frozen GPU-resident
/// [`StrandsDeciderModel`].
pub struct LoraTrainer<B: Backend> {
    model: Arc<StrandsDeciderModel<B>>,
    config: LoraConfig,
    layers: Vec<LayerLora<B>>,
    readout_weight_gpu: B::Buffer,
    rope: RopeCache<B>,
    scratch: LoraTrainScratch<B>,
    step: u64,
}

impl<B: Backend> std::fmt::Debug for LoraTrainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoraTrainer")
            .field("rank", &self.config.rank)
            .field("alpha", &self.config.alpha)
            .field("trainable_params", &self.trainable_param_count())
            .field("step", &self.step)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> LoraTrainer<B> {
    /// Total number of trainable FP32 LoRA parameters across all adapted layers.
    #[must_use]
    pub fn trainable_param_count(&self) -> usize {
        self.layers
            .iter()
            .flat_map(LayerLora::iter)
            .map(LoraParam::param_count)
            .sum()
    }

    /// Additional GPU memory allocated by the trainer (LoRA FP32+BF16+AdamW + activation
    /// workspace + GPU readout copy), excluding frozen base model weights.
    #[must_use]
    pub fn trainer_memory_bytes(&self) -> usize {
        let lora_bytes: usize = self
            .layers
            .iter()
            .flat_map(LayerLora::iter)
            .map(LoraParam::memory_bytes)
            .sum();
        lora_bytes + self.scratch.memory_bytes() + self.readout_weight_gpu.len_bytes()
    }

    /// Completed optimizer step count.
    #[must_use]
    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Active LoRA configuration.
    #[must_use]
    pub const fn config(&self) -> &LoraConfig {
        &self.config
    }

    /// Underlying frozen base model shared by this trainer.
    #[must_use]
    pub const fn model(&self) -> &Arc<StrandsDeciderModel<B>> {
        &self.model
    }
}

impl<B: StrandsDeciderBackend> LoraTrainer<B> {
    /// Initializes a static LoRA trainer attached to `model` (zero duplicate base weights).
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid config or GPU buffer allocation failure.
    pub fn new(model: Arc<StrandsDeciderModel<B>>, config: LoraConfig) -> Result<Self> {
        let tc = &model.config.text;
        config.validate(tc.num_hidden_layers)?;

        let dev = model.dev.as_ref();
        let target_set: HashSet<LoraTarget> = config.targets.iter().copied().collect();
        let (l_start, l_end) = config.layer_range.unwrap_or((0, tc.num_hidden_layers));
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let rank = config.rank;
        let mut rng = SplitMix64::new(config.seed);

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for (l, layer) in model.layers.iter().enumerate() {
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
            let q_dim = n_heads * layer.head_dim;
            let kv_dim = layer.kv_heads * layer.head_dim;
            let inter = layer.inter_dim;
            let (has_k, has_v) = match &layer.attn_proj {
                AttnProj::FusedQkv { k_eq_v, .. } => (true, !*k_eq_v),
                AttnProj::SharedQOnly { .. } => (false, false),
            };

            let opt8 = config.optimizer_8bit;
            let q = if target_set.contains(&LoraTarget::QProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::QProj,
                    d,
                    q_dim,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let k = if has_k && target_set.contains(&LoraTarget::KProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::KProj,
                    d,
                    kv_dim,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let v = if has_v && target_set.contains(&LoraTarget::VProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::VProj,
                    d,
                    kv_dim,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let o = if target_set.contains(&LoraTarget::OProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::OProj,
                    q_dim,
                    d,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let gate = if target_set.contains(&LoraTarget::GateProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::GateProj,
                    d,
                    inter,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let up = if target_set.contains(&LoraTarget::UpProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::UpProj,
                    d,
                    inter,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let down = if target_set.contains(&LoraTarget::DownProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::DownProj,
                    inter,
                    d,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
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

        let readout_weight_gpu = dev.device_buffer_from_slice(&model.readout_weight)?;
        let rope = RopeCache::build(dev, tc, 2048)?;
        let scratch = LoraTrainScratch::allocate(dev, tc, rank, 512, 16)?;

        Ok(Self {
            model,
            config,
            layers,
            readout_weight_gpu,
            rope,
            scratch,
            step: 0,
        })
    }

    /// Zeros all FP32 LoRA gradient accumulators on GPU.
    ///
    /// # Errors
    ///
    /// Propagates GPU command batch errors.
    pub fn zero_grad(&mut self) -> Result<()> {
        let dev = self.model.dev.as_ref();
        let mut batch = dev.begin_batch()?;
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let a_n = (p.rank * p.in_dim) as u32;
            let b_n = (p.out_dim * p.rank) as u32;
            self.model
                .kernels
                .zero_u32(&mut batch, p.a_grad.view(), a_n)?;
            self.model
                .kernels
                .zero_u32(&mut batch, p.b_grad.view(), b_n)?;
        }
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Evaluates one example with the active LoRA weights (forward only, no gradients).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_example(&mut self, ex: &LoraExample) -> Result<LoraEvalOutput> {
        let mut out = self.forward_batch_inner(&[ex], true)?;
        out.pop().ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("empty forward_batch output".to_owned())
        })
    }

    /// Evaluates a packed micro-batch of `B >= 1` examples in ONE GPU command batch with active
    /// LoRA weights (`clade:RES-233`, P0).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_batch(&mut self, examples: &[&LoraExample]) -> Result<Vec<LoraEvalOutput>> {
        self.forward_batch_inner(examples, true)
    }

    /// Evaluates one example using ONLY the frozen base weights (`apply_lora = false`) — zero-copy
    /// reference policy $\pi_{\text{ref}}(\cdot \mid x)$ for KL-regularized RL / GRPO without
    /// allocating a second model in VRAM (`clade:DES-466`, Phase 3).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_base_reference(&mut self, ex: &LoraExample) -> Result<LoraEvalOutput> {
        let mut out = self.forward_batch_inner(&[ex], false)?;
        out.pop().ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("empty forward_batch output".to_owned())
        })
    }

    /// Evaluates a packed micro-batch of `B >= 1` examples using ONLY frozen base weights
    /// (`apply_lora = false`, zero extra VRAM) in ONE GPU command batch.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_base_reference_batch(
        &mut self,
        examples: &[&LoraExample],
    ) -> Result<Vec<LoraEvalOutput>> {
        self.forward_batch_inner(examples, false)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn forward_batch_inner(
        &mut self,
        examples: &[&LoraExample],
        apply_lora: bool,
    ) -> Result<Vec<LoraEvalOutput>> {
        let (seqs, total_s, max_seq, v_opts, all_ids, pos_all, last_rows, last_pos) =
            pack_examples(examples)?;
        let batch_size = examples.len();
        let dev = self.model.dev.as_ref();
        let tc = &self.model.config.text;
        self.rope.ensure_capacity(dev, tc, max_seq)?;
        self.scratch
            .ensure_capacity(dev, tc, self.config.rank, total_s, batch_size)?;

        let ids_buf = dev.device_buffer_from_slice(&all_ids)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_rows)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos)?;

        let mut batch = dev.begin_batch()?;
        self.encode_forward_pass(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            last_row_buf.view(),
            last_pos_buf.view(),
            &seqs,
            total_s,
            v_opts,
            false,
            apply_lora,
        )?;
        // Copy raw logits [B, V] into host-visible buffer
        self.model.kernels.scatter_rows(
            &mut batch,
            self.scratch.logits_raw.view(),
            self.scratch.logits_host.view(),
            batch_size as u32,
            v_opts as u32,
            0,
        )?;
        batch.commit_and_wait()?;

        let raw_bytes = &self.scratch.logits_host.as_bytes()?[..batch_size * v_opts * 2];
        let mut results = Vec::with_capacity(batch_size);
        let softcap = self.model.config.decision.final_logit_softcapping;
        let temp = self.model.config.decision.temperature;
        for (bi, &ex) in examples.iter().enumerate() {
            let row_bytes = &raw_bytes[bi * v_opts * 2..(bi + 1) * v_opts * 2];
            let raw_logits: Vec<f32> = row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
                .collect();
            let probs = code_probabilities(&raw_logits, softcap, temp);
            let predicted = probs
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(idx, _)| idx);
            let nll = -probs[ex.target].max(1e-30).ln();
            results.push(LoraEvalOutput {
                probs,
                raw_logits,
                nll,
                predicted,
                correct: predicted == ex.target,
            });
        }
        Ok(results)
    }

    /// Runs a forward pass with active LoRA weights, invokes `loss_and_grad(&raw_logits)` to
    /// compute an arbitrary custom loss and exact logit gradient `d_logits_raw` (e.g., GRPO
    /// clipped surrogate + exact analytical KL + entropy, DPO, or asymmetric utility), and
    /// immediately backpropagates `d_logits_raw` through all 35 layers reusing the forward
    /// activations with ZERO extra forward pass (`clade:DES-466`, Phase 3).
    ///
    /// Returns `(custom_output, raw_logits)`.
    ///
    /// # Errors
    ///
    /// Propagates validation, user callback, or GPU execution errors.
    pub fn forward_backward_custom<T, F>(
        &mut self,
        ex: &LoraExample,
        loss_and_grad: F,
    ) -> Result<(T, Vec<f32>)>
    where
        F: FnOnce(&[f32]) -> Result<(T, Vec<f32>)>,
    {
        let mut opt_f = Some(loss_and_grad);
        let (mut outs, mut logits) = self.forward_backward_custom_batch(&[ex], |_, row| {
            let f = opt_f.take().ok_or_else(|| {
                StrandsDeciderError::InvalidRequest("callback already invoked".to_owned())
            })?;
            f(row)
        })?;
        let out = outs.pop().ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("empty custom batch output".to_owned())
        })?;
        let raw = logits.pop().ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("empty custom batch logits".to_owned())
        })?;
        Ok((out, raw))
    }

    /// Runs a packed varlen micro-batch forward + custom per-example FP64 loss/grad callback +
    /// single-batch 35-layer backward across all `B >= 1` examples (`clade:RES-233`, P0).
    ///
    /// Amortizes ALL 35 layers of weight reads across `B` examples (in particular turning the
    /// 20 KV-shared layers from `M = 1` GEMV into `M = B` batched GEMM!).
    ///
    /// # Errors
    ///
    /// Propagates validation, user callback, or GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn forward_backward_custom_batch<T, F>(
        &mut self,
        examples: &[&LoraExample],
        mut loss_and_grad: F,
    ) -> Result<(Vec<T>, Vec<Vec<f32>>)>
    where
        F: FnMut(usize, &[f32]) -> Result<(T, Vec<f32>)>,
    {
        let (seqs, total_s, max_seq, v_opts, all_ids, pos_all, last_rows, last_pos) =
            pack_examples(examples)?;
        let batch_size = examples.len();
        let dev = self.model.dev.as_ref();
        let tc = &self.model.config.text;
        let first_shared = tc.first_kv_shared_layer();
        let num_layers = tc.num_hidden_layers;

        let min_lora_layer = self
            .layers
            .iter()
            .position(|ll| ll.iter().next().is_some())
            .unwrap_or(num_layers);
        let need_kv_grads = min_lora_layer < first_shared;
        let use_ns_cache = need_kv_grads && total_s <= self.config.checkpoint_threshold_seq;

        self.rope.ensure_capacity(dev, tc, max_seq)?;
        self.scratch
            .ensure_capacity(dev, tc, self.config.rank, total_s, batch_size)?;
        if use_ns_cache {
            self.scratch
                .ensure_ns_cache(dev, tc, total_s, self.config.checkpoint_threshold_seq)?;
        }

        let ids_buf = dev.device_buffer_from_slice(&all_ids)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_rows)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos)?;

        // Phase A: Packed forward pass + read back tiny `[B, V]` logits
        {
            let mut batch = dev.begin_batch()?;
            self.encode_forward_pass(
                &mut batch,
                ids_buf.view(),
                pos_buf.view(),
                last_row_buf.view(),
                last_pos_buf.view(),
                &seqs,
                total_s,
                v_opts,
                use_ns_cache,
                true,
            )?;
            self.model.kernels.scatter_rows(
                &mut batch,
                self.scratch.logits_raw.view(),
                self.scratch.logits_host.view(),
                batch_size as u32,
                v_opts as u32,
                0,
            )?;
            batch.commit_and_wait()?;
        }

        let raw_bytes = &self.scratch.logits_host.as_bytes()?[..batch_size * v_opts * 2];
        let mut custom_outs = Vec::with_capacity(batch_size);
        let mut all_raw_logits = Vec::with_capacity(batch_size);
        let mut d_logits_bf16 = Vec::with_capacity(batch_size * v_opts);

        // Phase B: Custom FP64 loss & analytical logit gradient per example on CPU
        for bi in 0..batch_size {
            let row_bytes = &raw_bytes[bi * v_opts * 2..(bi + 1) * v_opts * 2];
            let raw_logits: Vec<f32> = row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
                .collect();
            let (out_i, d_i) = loss_and_grad(bi, &raw_logits)?;
            if d_i.len() != v_opts {
                return Err(StrandsDeciderError::InvalidRequest(format!(
                    "custom d_logits[{bi}] len ({}) != num_options ({v_opts})",
                    d_i.len()
                )));
            }
            d_logits_bf16.extend(d_i.iter().map(|&v| bf16::from_f32(v)));
            custom_outs.push(out_i);
            all_raw_logits.push(raw_logits);
        }
        let d_logits_buf = dev.device_buffer_from_slice(&d_logits_bf16)?;

        // Phase C: Single-batch 35-layer backward directly from `d_logits_buf[B, V]`
        {
            let mut batch = dev.begin_batch()?;
            self.encode_backward_from_d_logits(
                &mut batch,
                d_logits_buf.view(),
                pos_buf.view(),
                last_pos_buf.view(),
                &seqs,
                &last_rows,
                total_s,
                v_opts,
                min_lora_layer,
                need_kv_grads,
                use_ns_cache,
            )?;
            batch.commit_and_wait()?;
        }

        Ok((custom_outs, all_raw_logits))
    }

    /// Runs a full 35-layer forward + loss + 35-layer backward pass for one example in ONE single
    /// GPU command batch, accumulating FP32 gradients into every LoRA adapter's `a_grad`/`b_grad`.
    ///
    /// Pass `loss_weight = 1.0 / grad_accum_steps as f32` for mini-batch gradient accumulation, or
    /// an advantage weight for `ReadoutLossMode::Linear` RL updates.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_backward(
        &mut self,
        ex: &LoraExample,
        loss_weight: f32,
    ) -> Result<LoraStepStats> {
        let mut stats = self.forward_backward_batch(&[ex], &[loss_weight])?;
        stats.pop().ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("empty forward_backward_batch output".to_owned())
        })
    }

    /// Runs a full 35-layer packed varlen forward + loss + 35-layer backward pass for `B >= 1`
    /// examples in ONE single GPU command batch (`clade:RES-233`, P0).
    ///
    /// All non-shared layers (`0..first_shared`) execute on the contiguous packed sequence
    /// `[sum(S_b), D]` (zero padding waste) and all KV-shared layers (`first_shared..L`) execute
    /// on `[B, D]`, amortizing weight memory traffic by `B`x.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub fn forward_backward_batch(
        &mut self,
        examples: &[&LoraExample],
        loss_weights: &[f32],
    ) -> Result<Vec<LoraStepStats>> {
        if examples.len() != loss_weights.len() {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "examples len ({}) != loss_weights len ({})",
                examples.len(),
                loss_weights.len()
            )));
        }
        let (seqs, total_s, max_seq, v_opts, all_ids, pos_all, last_rows, last_pos) =
            pack_examples(examples)?;
        let loss_mode = examples[0].loss_mode;
        for (bi, ex) in examples.iter().enumerate() {
            if ex.loss_mode != loss_mode {
                return Err(StrandsDeciderError::InvalidRequest(format!(
                    "batch example {bi} loss_mode ({:?}) != batch[0] ({loss_mode:?})",
                    ex.loss_mode
                )));
            }
        }
        let batch_size = examples.len();
        let dev = self.model.dev.as_ref();
        let tc = &self.model.config.text;
        let first_shared = tc.first_kv_shared_layer();
        let num_layers = tc.num_hidden_layers;

        let min_lora_layer = self
            .layers
            .iter()
            .position(|ll| ll.iter().next().is_some())
            .unwrap_or(num_layers);
        let need_kv_grads = min_lora_layer < first_shared;
        let use_ns_cache = need_kv_grads && total_s <= self.config.checkpoint_threshold_seq;

        self.rope.ensure_capacity(dev, tc, max_seq)?;
        self.scratch
            .ensure_capacity(dev, tc, self.config.rank, total_s, batch_size)?;
        if use_ns_cache {
            self.scratch
                .ensure_ns_cache(dev, tc, total_s, self.config.checkpoint_threshold_seq)?;
        }

        let targets: Vec<u32> = examples.iter().map(|e| e.target as u32).collect();

        let ids_buf = dev.device_buffer_from_slice(&all_ids)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_rows)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos)?;
        let target_buf = dev.device_buffer_from_slice(&targets)?;
        let weight_buf = dev.device_buffer_from_slice(loss_weights)?;

        let mut batch = dev.begin_batch()?;

        // 1. Packed 35-layer forward pass
        self.encode_forward_pass(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            last_row_buf.view(),
            last_pos_buf.view(),
            &seqs,
            total_s,
            v_opts,
            use_ns_cache,
            true,
        )?;
        // Copy raw logits [B, V] to host for argmax prediction metric
        self.model.kernels.scatter_rows(
            &mut batch,
            self.scratch.logits_raw.view(),
            self.scratch.logits_host.view(),
            batch_size as u32,
            v_opts as u32,
            0,
        )?;

        // 2. Readout softcap + temperature + loss backward on [B, V]
        let train = self.model.kernels.train_ops();
        let ce_params = ReadoutCeBwdParams {
            rows: batch_size as u32,
            vocab: v_opts as u32,
            mode: loss_mode as u32,
            softcap: self.model.config.decision.final_logit_softcapping,
            temperature: self.model.config.decision.temperature,
            emd_weight: self.config.emd_weight,
            _pad0: 0,
            _pad1: 0,
        };
        train.readout_ce_bwd_bf16(
            &mut batch,
            self.scratch.logits_raw.view(),
            target_buf.view(),
            weight_buf.view(),
            self.scratch.d_logits_raw.view(),
            self.scratch.loss_host.view(),
            self.scratch.logprob_host.view(),
            self.scratch.entropy_host.view(),
            &ce_params,
        )?;
        batch.barrier()?;

        // 3. Full 35-layer packed backward from `d_logits_raw[B, V]`
        self.encode_backward_from_d_logits(
            &mut batch,
            self.scratch.d_logits_raw.view(),
            pos_buf.view(),
            last_pos_buf.view(),
            &seqs,
            &last_rows,
            total_s,
            v_opts,
            min_lora_layer,
            need_kv_grads,
            use_ns_cache,
        )?;

        batch.commit_and_wait()?;

        let losses = read_f32_slice::<B>(&self.scratch.loss_host, batch_size)?;
        let logprobs = read_f32_slice::<B>(&self.scratch.logprob_host, batch_size)?;
        let entropies = read_f32_slice::<B>(&self.scratch.entropy_host, batch_size)?;
        let raw_bytes = &self.scratch.logits_host.as_bytes()?[..batch_size * v_opts * 2];

        let mut out = Vec::with_capacity(batch_size);
        for (bi, &ex) in examples.iter().enumerate() {
            let row_bytes = &raw_bytes[bi * v_opts * 2..(bi + 1) * v_opts * 2];
            let predicted = row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    bf16::from_le_bytes(**a)
                        .to_f32()
                        .total_cmp(&bf16::from_le_bytes(**b).to_f32())
                })
                .map_or(0, |(idx, _)| idx);
            out.push(LoraStepStats {
                loss: losses[bi],
                logprob: logprobs[bi],
                entropy: entropies[bi],
                predicted,
                correct: predicted == ex.target,
            });
        }
        Ok(out)
    }

    /// Computes global L2 gradient norm across all LoRA parameters, applies gradient clipping, and
    /// runs fused FP32 AdamW + zero-grad + BF16 sync in ONE GPU command batch.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn optim_step(&mut self, lr: f32) -> Result<OptimStepStats> {
        let dev = self.model.dev.as_ref();
        let train = self.model.kernels.train_ops();

        // Pass 1: global L2 gradient norm squared across all LoRA A and B tensors in ONE GPU batch!
        let mut total_blocks = 0_usize;
        {
            let mut batch = dev.begin_batch()?;
            for p in self.layers.iter().flat_map(LayerLora::iter) {
                for (grad_buf, count) in [
                    (&p.a_grad, p.rank * p.in_dim),
                    (&p.b_grad, p.out_dim * p.rank),
                ] {
                    let blocks = count.div_ceil(256).clamp(1, GRAD_NORM_BLOCKS_PER_TENSOR);
                    let dst = self
                        .scratch
                        .grad_norm_host
                        .slice(total_blocks * 4, blocks * 4)?;
                    train.grad_norm_sq_f32(&mut batch, grad_buf.view(), dst, count, blocks)?;
                    total_blocks += blocks;
                }
            }
            batch.commit_and_wait()?;
        }
        let mut norm_sq_total = 0.0_f64;
        if total_blocks > 0 {
            let raw = &self.scratch.grad_norm_host.as_bytes()?[..total_blocks * 4];
            for &chunk in raw.as_chunks::<4>().0 {
                norm_sq_total += f64::from(f32::from_le_bytes(chunk));
            }
        }
        let grad_norm = norm_sq_total.sqrt() as f32;
        let grad_scale = if self.config.grad_clip_norm > 0.0
            && grad_norm.is_finite()
            && grad_norm > self.config.grad_clip_norm
        {
            self.config.grad_clip_norm / grad_norm
        } else {
            1.0
        };

        // Pass 2: fused FP32 AdamW + zero_grad + sync_bf16 for all LoRA tensors in one batch
        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0 - self.config.beta1.powi(t);
        let bc2 = 1.0 - self.config.beta2.powi(t);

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
            p.a_opt.encode_step(
                train,
                &mut batch,
                p.a_f32.view(),
                p.a_grad.view(),
                p.a_bf16.view(),
                &a_params,
            )?;

            let b_params = AdamWStepParams {
                count: (p.out_dim * p.rank) as u32,
                lr: lr * self.config.lora_plus_b_lr_ratio,
                ..a_params
            };
            p.b_opt.encode_step(
                train,
                &mut batch,
                p.b_f32.view(),
                p.b_grad.view(),
                p.b_bf16.view(),
                &b_params,
            )?;
        }
        batch.commit_and_wait()?;

        Ok(OptimStepStats {
            step: self.step,
            lr,
            grad_norm,
            grad_scale,
        })
    }

    /// Merges all active LoRA adapters directly into the base model's BF16 GPU weights in-place:
    /// `W' = W + (alpha / rank) * B @ A` (`clade:RES-233`, P3 zero-overhead deployment).
    ///
    /// Executes all adapter merges across all layers in a single GPU command batch (< 2 ms) with
    /// zero extra weight allocations. After merging, plain
    /// [`StrandsDeciderModel::forward_token_ids`] inference produces the exact LoRA-adapted
    /// predictions with **0% runtime adapter overhead**.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError::Config`] if any adapted base weight is quantized (`Q4`/`Q8`)
    /// rather than `BaseQuantMode::Bf16`, or propagates GPU execution errors.
    pub fn merge_into_base_bf16(&self) -> Result<usize> {
        let dev = self.model.dev.as_ref();
        let train = self.model.kernels.train_ops();
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let scale = self.config.scale();

        fn expect_bf16<'a, B: Backend>(
            lw: &'a crate::model::LinearWeight<B>,
            name: &str,
        ) -> Result<&'a B::Buffer> {
            match lw {
                crate::model::LinearWeight::Bf16(buf) => Ok(buf),
                crate::model::LinearWeight::Quant(_)
                | crate::model::LinearWeight::Mixed(_)
                | crate::model::LinearWeight::Marlin(_) => {
                    Err(StrandsDeciderError::Config(format!(
                        "cannot merge LoRA in-place into quantized base weight '{name}'; load \
                         model with BaseQuantMode::Bf16 to merge"
                    )))
                }
            }
        }

        let mut batch = dev.begin_batch()?;
        let mut merged = 0_usize;

        for (l, (layer, lora)) in self.model.layers.iter().zip(self.layers.iter()).enumerate() {
            let hd = layer.head_dim;
            let kv_h = layer.kv_heads;
            let q_dim = n_heads * hd;
            let kv_dim = kv_h * hd;
            let inter = layer.inter_dim;

            match &layer.attn_proj {
                AttnProj::FusedQkv { qkv_proj, .. } => {
                    if lora.q.is_some() || lora.k.is_some() || lora.v.is_some() {
                        let w = expect_bf16(qkv_proj, &format!("layers.{l}.qkv_proj"))?;
                        for (lp_opt, row_off) in
                            [(&lora.q, 0), (&lora.k, q_dim), (&lora.v, q_dim + kv_dim)]
                        {
                            if let Some(lp) = lp_opt {
                                let dst = w.slice(row_off * d * 2, lp.out_dim * d * 2)?;
                                train.bf16_gemm_nn(
                                    &mut batch,
                                    lp.b_bf16.view(),
                                    lp.a_bf16.view(),
                                    dst,
                                    lp.out_dim,
                                    lp.rank,
                                    lp.in_dim,
                                    scale,
                                    1.0,
                                    false,
                                )?;
                                merged += 1;
                            }
                        }
                    }
                }
                AttnProj::SharedQOnly { q_proj } => {
                    if let Some(lp) = &lora.q {
                        let w = expect_bf16(q_proj, &format!("layers.{l}.q_proj"))?;
                        train.bf16_gemm_nn(
                            &mut batch,
                            lp.b_bf16.view(),
                            lp.a_bf16.view(),
                            w.view(),
                            lp.out_dim,
                            lp.rank,
                            lp.in_dim,
                            scale,
                            1.0,
                            false,
                        )?;
                        merged += 1;
                    }
                }
            }

            if let Some(lp) = &lora.o {
                let w = expect_bf16(&layer.o_proj, &format!("layers.{l}.o_proj"))?;
                train.bf16_gemm_nn(
                    &mut batch,
                    lp.b_bf16.view(),
                    lp.a_bf16.view(),
                    w.view(),
                    lp.out_dim,
                    lp.rank,
                    lp.in_dim,
                    scale,
                    1.0,
                    false,
                )?;
                merged += 1;
            }

            if lora.gate.is_some() || lora.up.is_some() {
                let w = expect_bf16(&layer.gate_up_proj, &format!("layers.{l}.gate_up_proj"))?;
                for (lp_opt, row_off) in [(&lora.gate, 0), (&lora.up, inter)] {
                    if let Some(lp) = lp_opt {
                        let dst = w.slice(row_off * d * 2, lp.out_dim * d * 2)?;
                        train.bf16_gemm_nn(
                            &mut batch,
                            lp.b_bf16.view(),
                            lp.a_bf16.view(),
                            dst,
                            lp.out_dim,
                            lp.rank,
                            lp.in_dim,
                            scale,
                            1.0,
                            false,
                        )?;
                        merged += 1;
                    }
                }
            }

            if let Some(lp) = &lora.down {
                let w = expect_bf16(&layer.down_proj, &format!("layers.{l}.down_proj"))?;
                train.bf16_gemm_nn(
                    &mut batch,
                    lp.b_bf16.view(),
                    lp.a_bf16.view(),
                    w.view(),
                    lp.out_dim,
                    lp.rank,
                    lp.in_dim,
                    scale,
                    1.0,
                    false,
                )?;
                merged += 1;
            }
        }

        batch.commit_and_wait()?;
        self.model.clear_state_kv_cache();
        Ok(merged)
    }

    /// Exports the trained LoRA adapter in standard HuggingFace PEFT + `tensa.artifact/1` format:
    /// `adapter_model.safetensors`, `adapter_config.json`, and `manifest.json`.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on GPU readback, serialization, or filesystem errors.
    #[allow(clippy::disallowed_methods)]
    pub fn export_peft(&self, out_dir: &Path, prompt_sha256: &str) -> Result<()> {
        std::fs::create_dir_all(out_dir)?;

        let mut raw_tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let a_bytes = self.read_bf16_matrix_bytes(&p.a_bf16, p.rank, p.in_dim)?;
            let b_bytes = self.read_bf16_matrix_bytes(&p.b_bf16, p.out_dim, p.rank)?;
            let prefix = format!(
                "base_model.model.model.language_model.layers.{}.{}",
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
                StrandsDeciderError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.insert(name.clone(), view);
        }
        let st_bytes =
            safetensors::serialize(&views, None).map_err(|e| StrandsDeciderError::Weight {
                name: "adapter_model.safetensors".to_owned(),
                reason: e.to_string(),
            })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();
        std::fs::write(out_dir.join("adapter_model.safetensors"), &st_bytes)?;

        let target_modules: Vec<&str> = self
            .config
            .targets
            .iter()
            .map(|t| t.peft_module_name())
            .collect();
        let adapter_cfg = serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.config.rank,
            "lora_alpha": self.config.alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": target_modules,
            "inference_mode": true,
        });
        std::fs::write(
            out_dir.join("adapter_config.json"),
            serde_json::to_string_pretty(&adapter_cfg)?,
        )?;

        let manifest = serde_json::json!({
            "schema": "tensa.artifact/1",
            "kind": "lora_adapter",
            "model_type": self.model.config.model_type,
            "adapter_file": "adapter_model.safetensors",
            "adapter_blake3": blake3_hex,
            "prompt_sha256": prompt_sha256,
            "rank": self.config.rank,
            "alpha": self.config.alpha,
            "layer_range": self.config.layer_range,
            "trainable_params": self.trainable_param_count(),
            "step": self.step,
        });
        std::fs::write(
            out_dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        Ok(())
    }

    /// Loads LoRA weights from a PEFT / `tensa.artifact/1` directory into FP32 masters and synced
    /// BF16 compute buffers, verifying BLAKE3 checksum when `manifest.json` is present.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on checksum mismatch, missing tensor, or shape mismatch.
    #[allow(clippy::disallowed_methods)]
    pub fn load_peft(&mut self, adapter_dir: &Path) -> Result<()> {
        let st_bytes = std::fs::read(adapter_dir.join("adapter_model.safetensors"))?;
        let manifest_path = adapter_dir.join("manifest.json");
        if manifest_path.exists() {
            let m_text = std::fs::read_to_string(&manifest_path)?;
            let m_val: serde_json::Value = serde_json::from_str(&m_text)?;
            if let Some(expected) = m_val.get("adapter_blake3").and_then(|v| v.as_str()) {
                let actual = blake3::hash(&st_bytes).to_hex().to_string();
                if actual != expected {
                    return Err(StrandsDeciderError::Weight {
                        name: "adapter_model.safetensors".to_owned(),
                        reason: format!(
                            "BLAKE3 checksum mismatch: expected {expected}, got {actual}"
                        ),
                    });
                }
            }
        }

        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| StrandsDeciderError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let dev = self.model.dev.as_ref();

        for p in self.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let prefix = format!(
                "base_model.model.model.language_model.layers.{}.{}",
                p.layer,
                p.target.layer_subpath()
            );
            let a_name = format!("{prefix}.lora_A.weight");
            let b_name = format!("{prefix}.lora_B.weight");
            let (a_f32, a_bf16) = decode_peft_tensor(&st, &a_name, &[p.rank, p.in_dim])?;
            let (b_f32, b_bf16) = decode_peft_tensor(&st, &b_name, &[p.out_dim, p.rank])?;
            p.a_f32 = dev.device_buffer_from_slice(&a_f32)?;
            p.a_bf16 = dev.device_buffer_from_slice(&a_bf16)?;
            p.b_f32 = dev.device_buffer_from_slice(&b_f32)?;
            p.b_bf16 = dev.device_buffer_from_slice(&b_bf16)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal forward / recompute / backward encoders
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_backward_from_d_logits(
        &self,
        batch: &mut B::Batch,
        d_logits_raw: B::View<'_>,
        pos_buf: B::View<'_>,
        last_pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        last_rows: &[u32],
        total_s: usize,
        v_opts: usize,
        min_lora_layer: usize,
        need_kv_grads: bool,
        use_ns_cache: bool,
    ) -> Result<()> {
        let batch_size = seqs.len();
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let first_shared = tc.first_kv_shared_layer();
        let num_layers = tc.num_hidden_layers;
        let eps = tc.rms_norm_eps;
        let train = self.model.kernels.train_ops();

        // Readout linear backward: d_final_hidden[B, D] = d_logits_raw[B, V] @ readout_W[V, D]
        let readout_slice = self.readout_weight_gpu.slice(0, v_opts * d * 2)?;
        train.bf16_gemm_nn(
            batch,
            d_logits_raw,
            readout_slice,
            self.scratch.d_final_hidden.view(),
            batch_size,
            v_opts,
            d,
            1.0,
            0.0,
            false,
        )?;
        batch.barrier()?;

        // Final RMSNorm backward -> dh_sliced[B, D]
        train.rmsnorm_bwd_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.d_final_hidden.view(),
            self.scratch.dh_sliced.view(),
            batch_size,
            d,
            true,
            eps,
            0.0,
        )?;

        // Zero FP32 shared KV gradient accumulators before sweeping layers (L-1)..first_shared
        if need_kv_grads {
            let fl_kv_h = tc
                .num_global_key_value_heads
                .unwrap_or(tc.num_key_value_heads);
            let sl_kv_elems = (total_s * tc.num_key_value_heads * tc.head_dim) as u32;
            let fl_kv_elems = (total_s * fl_kv_h * tc.global_head_dim) as u32;
            self.model.kernels.zero_u32(
                batch,
                self.scratch.dk_shared_sl_f32.view(),
                sl_kv_elems,
            )?;
            self.model.kernels.zero_u32(
                batch,
                self.scratch.dv_shared_sl_f32.view(),
                sl_kv_elems,
            )?;
            self.model.kernels.zero_u32(
                batch,
                self.scratch.dk_shared_fl_f32.view(),
                fl_kv_elems,
            )?;
            self.model.kernels.zero_u32(
                batch,
                self.scratch.dv_shared_fl_f32.view(),
                fl_kv_elems,
            )?;
        }
        batch.barrier()?;

        // Backward across KV-shared layers (num_layers-1 ..= max(first_shared, min_lora_layer))
        let shared_stop = first_shared.max(min_lora_layer);
        for l in (shared_stop..num_layers).rev() {
            self.encode_shared_layer_backward(
                batch,
                l,
                B::reborrow(last_pos_buf),
                seqs,
                need_kv_grads,
            )?;
        }

        // Expand dh_sliced[B, D] into dh_full[total_s, D] at `last_rows[0..B]`
        if need_kv_grads {
            if batch_size == 1 {
                self.model.kernels.scatter_single_row_zero(
                    batch,
                    self.scratch.dh_sliced.view(),
                    self.scratch.dh_full.view(),
                    total_s as u32,
                    d as u32,
                    last_rows[0],
                )?;
                batch.barrier()?;
            } else {
                self.model.kernels.zero_u32(
                    batch,
                    self.scratch.dh_full.view(),
                    (total_s * d).div_ceil(2) as u32,
                )?;
                batch.barrier()?;
                for (bi, &dst_row) in last_rows.iter().enumerate() {
                    let src_row = self.scratch.dh_sliced.slice(bi * d * 2, d * 2)?;
                    self.model.kernels.scatter_rows(
                        batch,
                        src_row,
                        self.scratch.dh_full.view(),
                        1,
                        d as u32,
                        dst_row,
                    )?;
                }
                batch.barrier()?;
            }

            for l in (min_lora_layer..first_shared).rev() {
                self.encode_non_shared_layer_backward(
                    batch,
                    l,
                    B::reborrow(pos_buf),
                    seqs,
                    total_s,
                    l > min_lora_layer,
                    use_ns_cache,
                )?;
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation
    )]
    fn encode_forward_pass(
        &self,
        batch: &mut B::Batch,
        ids_buf: B::View<'_>,
        pos_buf: B::View<'_>,
        last_row_buf: B::View<'_>,
        last_pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        total_s: usize,
        v_opts: usize,
        use_ns_cache: bool,
        apply_lora: bool,
    ) -> Result<()> {
        let batch_size = seqs.len();
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let k = &self.model.kernels;
        let ts = &self.scratch;

        // 1. Embeddings into `layer_inputs[0]` (or `post_ns_hidden` if first_shared == 0)
        let h0_view = if first_shared > 0 {
            ts.layer_inputs[0].view()
        } else {
            ts.post_ns_hidden.view()
        };
        k.embed_gather_scaled(
            batch,
            B::reborrow(ids_buf),
            self.model.embed_tokens.view(),
            B::reborrow(h0_view),
            total_s as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        // 2. Per-Layer Embeddings (frozen)
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.model.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            k.embed_gather_scaled(
                batch,
                ids_buf,
                ple_w.embed_tokens_per_layer.view(),
                tok_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            k.linear_bf16(
                batch,
                h0_view,
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            k.ple_combine(
                batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_s as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        // 3. Non-shared layers `0..first_shared` on packed `[total_s, D]`
        for l in 0..first_shared {
            let h_in = ts.layer_inputs[l].view();
            let h_out = if l + 1 < first_shared {
                ts.layer_inputs[l + 1].view()
            } else {
                ts.post_ns_hidden.view()
            };
            self.encode_non_shared_layer_forward(
                batch,
                l,
                h_in,
                Some(h_out),
                B::reborrow(pos_buf),
                seqs,
                total_s,
                true,
                use_ns_cache,
                apply_lora,
            )?;
        }

        // 4. Exact last-token gather `[total_s, D]` -> `[B, D]` before KV-shared layers
        let first_sh_in = if first_shared < num_layers {
            ts.shared_caches[0].h_in.view()
        } else {
            ts.pre_final_hidden.view()
        };
        k.gather_rows(
            batch,
            ts.post_ns_hidden.view(),
            B::reborrow(last_row_buf),
            first_sh_in,
            batch_size as u32,
            d as u32,
            1,
            (total_s * d) as u32,
            (batch_size * d) as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            k.gather_rows(
                batch,
                layer_ple.view(),
                B::reborrow(last_row_buf),
                sliced_ple.view(),
                batch_size as u32,
                ple_dim as u32,
                num_layers as u32,
                (total_s * ple_dim) as u32,
                (batch_size * ple_dim) as u32,
            )?;
        }
        batch.barrier()?;

        // 5. KV-shared layers `first_shared..num_layers` on `[B, D]` (caching all activations!)
        for l in first_shared..num_layers {
            let cache_idx = l - first_shared;
            let h_out = if l + 1 < num_layers {
                ts.shared_caches[cache_idx + 1].h_in.view()
            } else {
                ts.pre_final_hidden.view()
            };
            self.encode_shared_layer_forward(
                batch,
                l,
                cache_idx,
                h_out,
                B::reborrow(last_pos_buf),
                seqs,
                apply_lora,
            )?;
        }

        // 6. Final RMSNorm -> Readout logits `[B, V]`
        k.rmsnorm(
            batch,
            ts.pre_final_hidden.view(),
            Some(self.model.final_norm.view()),
            ts.final_hidden.view(),
            batch_size as u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;
        let readout_slice = self.readout_weight_gpu.slice(0, v_opts * d * 2)?;
        k.linear_bf16(
            batch,
            ts.final_hidden.view(),
            readout_slice,
            ts.logits_raw.view(),
            batch_size as u32,
            v_opts as u32,
            d as u32,
        )?;
        batch.barrier()?;
        Ok(())
    }

    /// Runs layer `l < first_shared` forward into either `ts.ns_caches[l]` (`use_ns_cache = true`)
    /// or the single shared `ts.ns_scratch` (`use_ns_cache = false`). Writes `h_out` when
    /// `h_out_opt` is `Some`.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer_forward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        h_in: B::View<'_>,
        h_out_opt: Option<B::View<'_>>,
        pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        total_s: usize,
        store_shared: bool,
        use_ns_cache: bool,
        apply_lora: bool,
    ) -> Result<()> {
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let layer = &self.model.layers[l];
        let lora = &self.layers[l];
        let k = &self.model.kernels;
        let ts = &self.scratch;
        let acts = if use_ns_cache {
            &ts.ns_caches[l]
        } else {
            &ts.ns_scratch
        };
        let scale = self.config.scale();

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let hd = layer.head_dim;
        let kv_h = layer.kv_heads;
        let q_dim = n_heads * hd;
        let kv_dim = kv_h * hd;
        let qkv_dim = q_dim + if *k_eq_v { kv_dim } else { 2 * kv_dim };
        let inter = layer.inter_dim;
        let s_u32 = total_s as u32;

        let (cos_v, sin_v) = match layer.attn_type {
            LayerAttentionType::SlidingAttention => {
                (self.rope.sl_cos.view(), self.rope.sl_sin.view())
            }
            LayerAttentionType::FullAttention => (self.rope.fl_cos.view(), self.rope.fl_sin.view()),
        };
        let (k_dst_buf, v_dst_buf) = if store_shared && layer.stores_shared_kv {
            match layer.attn_type {
                LayerAttentionType::SlidingAttention => (&ts.shared_sl_k, &ts.shared_sl_v),
                LayerAttentionType::FullAttention => (&ts.shared_fl_k, &ts.shared_fl_v),
            }
        } else {
            (&acts.k, &acts.v)
        };

        // 1. input_layernorm
        k.rmsnorm(
            batch,
            B::reborrow(h_in),
            Some(layer.input_layernorm.view()),
            acts.n1.view(),
            s_u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;

        // 2. qkv_proj + LoRA_{q, k, v} (overlaps base GEMM + LoRA A projections to cut barriers)
        k.linear_weight_fwd(
            batch,
            acts.n1.view(),
            qkv_proj,
            acts.qkv.view(),
            s_u32,
            qkv_dim as u32,
            d as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                acts.n1.view(),
                &[
                    (lora.q.as_ref(), 0),
                    (lora.k.as_ref(), q_dim),
                    (lora.v.as_ref(), q_dim + kv_dim),
                ],
                acts.qkv.view(),
                total_s,
                qkv_dim,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }

        // 3. qkv_norm_rope_split + packed varlen prefix_bidir_sdpa (concurrent across sequences!)
        k.qkv_norm_rope_split(
            batch,
            acts.qkv.view(),
            layer.q_norm.view(),
            k_norm.view(),
            pos_buf,
            cos_v,
            sin_v,
            acts.q.view(),
            k_dst_buf.view(),
            v_dst_buf.view(),
            QkvNormRopeSplitParams {
                s: s_u32,
                n_heads: n_heads as u32,
                kv_heads: kv_h as u32,
                head_dim: hd as u32,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        for seq in seqs {
            let q_sl = acts
                .q
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let k_sl = k_dst_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let v_sl = v_dst_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let o_sl = acts
                .attn_out
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            k.prefix_bidir_sdpa(
                batch,
                q_sl,
                k_sl,
                v_sl,
                o_sl,
                PrefixBidirSdpaParams {
                    q_len: seq.seq_len as u32,
                    kv_len: seq.seq_len as u32,
                    n_heads: n_heads as u32,
                    kv_heads: kv_h as u32,
                    head_dim: hd as u32,
                    split: seq.state_len as u32,
                    scale: 1.0,
                    _pad: 0,
                },
            )?;
        }
        batch.barrier()?;

        // 4. o_proj + LoRA_o + post_attention_layernorm + residual -> h1
        k.linear_weight_fwd(
            batch,
            acts.attn_out.view(),
            &layer.o_proj,
            acts.o_raw.view(),
            s_u32,
            d as u32,
            q_dim as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                acts.attn_out.view(),
                &[(lora.o.as_ref(), 0)],
                acts.o_raw.view(),
                total_s,
                d,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.rmsnorm(
            batch,
            acts.o_raw.view(),
            Some(layer.post_attention_layernorm.view()),
            ts.tmp_d.view(),
            s_u32,
            d as u32,
            eps,
        )?;
        k.scatter_rows(batch, h_in, acts.h1.view(), s_u32, d as u32, 0)?;
        batch.barrier()?;
        k.residual_add_scaled(
            batch,
            acts.h1.view(),
            ts.tmp_d.view(),
            (total_s * d) as u32,
            1.0,
        )?;
        batch.barrier()?;

        // 5. pre_ff_layernorm + gate_up + LoRA_{gate, up} + geglu_split + down + LoRA_down
        k.rmsnorm(
            batch,
            acts.h1.view(),
            Some(layer.pre_feedforward_layernorm.view()),
            acts.n2.view(),
            s_u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;
        k.linear_weight_fwd(
            batch,
            acts.n2.view(),
            &layer.gate_up_proj,
            acts.gate_up.view(),
            s_u32,
            (inter * 2) as u32,
            d as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                acts.n2.view(),
                &[(lora.gate.as_ref(), 0), (lora.up.as_ref(), inter)],
                acts.gate_up.view(),
                total_s,
                inter * 2,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.geglu_split(
            batch,
            acts.gate_up.view(),
            acts.ff_mid.view(),
            s_u32,
            inter as u32,
        )?;
        batch.barrier()?;
        k.linear_weight_fwd(
            batch,
            acts.ff_mid.view(),
            &layer.down_proj,
            acts.down_raw.view(),
            s_u32,
            d as u32,
            inter as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                acts.ff_mid.view(),
                &[(lora.down.as_ref(), 0)],
                acts.down_raw.view(),
                total_s,
                d,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.rmsnorm(
            batch,
            acts.down_raw.view(),
            Some(layer.post_feedforward_layernorm.view()),
            ts.tmp_d.view(),
            s_u32,
            d as u32,
            eps,
        )?;
        k.scatter_rows(batch, acts.h1.view(), acts.h2.view(), s_u32, d as u32, 0)?;
        batch.barrier()?;
        k.residual_add_scaled(
            batch,
            acts.h2.view(),
            ts.tmp_d.view(),
            (total_s * d) as u32,
            1.0,
        )?;
        batch.barrier()?;

        // 6. PLE block + optional layer_scalar output write
        if let (Some(lple), Some(layer_ple), Some(pg_raw), Some(pg_act), Some(p_proj)) = (
            &layer.ple,
            ts.ple_layer_major.as_ref(),
            acts.pg_raw.as_ref(),
            acts.pg_act.as_ref(),
            acts.p_proj.as_ref(),
        ) {
            let ple_in = layer_ple.slice(l * total_s * ple_dim * 2, total_s * ple_dim * 2)?;
            k.linear_weight_fwd(
                batch,
                acts.h2.view(),
                &lple.input_gate,
                pg_raw.view(),
                s_u32,
                ple_dim as u32,
                d as u32,
            )?;
            batch.barrier()?;
            k.geglu_mul(
                batch,
                pg_raw.view(),
                ple_in,
                pg_act.view(),
                (total_s * ple_dim) as u32,
            )?;
            batch.barrier()?;
            k.linear_weight_fwd(
                batch,
                pg_act.view(),
                &lple.projection,
                p_proj.view(),
                s_u32,
                d as u32,
                ple_dim as u32,
            )?;
            batch.barrier()?;
            if let Some(h_out) = h_out_opt {
                k.rmsnorm(
                    batch,
                    p_proj.view(),
                    Some(lple.post_norm.view()),
                    ts.tmp_d.view(),
                    s_u32,
                    d as u32,
                    eps,
                )?;
                k.scatter_rows(
                    batch,
                    acts.h2.view(),
                    B::reborrow(h_out),
                    s_u32,
                    d as u32,
                    0,
                )?;
                batch.barrier()?;
                k.residual_add_scaled(
                    batch,
                    h_out,
                    ts.tmp_d.view(),
                    (total_s * d) as u32,
                    layer.layer_scalar,
                )?;
                batch.barrier()?;
            }
        } else if let Some(h_out) = h_out_opt {
            k.scatter_rows(
                batch,
                acts.h2.view(),
                B::reborrow(h_out),
                s_u32,
                d as u32,
                0,
            )?;
            batch.barrier()?;
            if (layer.layer_scalar - 1.0).abs() > 0.0 {
                k.scale_inplace(batch, h_out, (total_s * d) as u32, layer.layer_scalar)?;
                batch.barrier()?;
            }
        }

        Ok(())
    }

    /// Runs KV-shared layer `l >= first_shared` forward on `[B, D]`, saving every activation into
    /// `ts.shared_caches[cache_idx]` so backward needs ZERO recomputation.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_shared_layer_forward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        cache_idx: usize,
        h_out: B::View<'_>,
        last_pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        apply_lora: bool,
    ) -> Result<()> {
        let batch_size = seqs.len();
        let b_u32 = batch_size as u32;
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let layer = &self.model.layers[l];
        let lora = &self.layers[l];
        let k = &self.model.kernels;
        let ts = &self.scratch;
        let c = &ts.shared_caches[cache_idx];
        let scale = self.config.scale();

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };
        let hd = layer.head_dim;
        let kv_h = layer.kv_heads;
        let q_dim = n_heads * hd;
        let kv_dim = kv_h * hd;
        let inter = layer.inter_dim;

        let (cos_v, sin_v, k_src_buf, v_src_buf) = match layer.attn_type {
            LayerAttentionType::SlidingAttention => (
                self.rope.sl_cos.view(),
                self.rope.sl_sin.view(),
                &ts.shared_sl_k,
                &ts.shared_sl_v,
            ),
            LayerAttentionType::FullAttention => (
                self.rope.fl_cos.view(),
                self.rope.fl_sin.view(),
                &ts.shared_fl_k,
                &ts.shared_fl_v,
            ),
        };

        // 1. input_layernorm -> q_proj + LoRA_q -> q_norm (non-destructive) -> rope_half on [B,
        //    ...]
        k.rmsnorm(
            batch,
            c.h_in.view(),
            Some(layer.input_layernorm.view()),
            c.n1.view(),
            b_u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;
        k.linear_weight_fwd(
            batch,
            c.n1.view(),
            q_proj,
            c.q_raw.view(),
            b_u32,
            q_dim as u32,
            d as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                c.n1.view(),
                &[(lora.q.as_ref(), 0)],
                c.q_raw.view(),
                batch_size,
                q_dim,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.rmsnorm(
            batch,
            c.q_raw.view(),
            Some(layer.q_norm.view()),
            c.q.view(),
            (batch_size * n_heads) as u32,
            hd as u32,
            eps,
        )?;
        batch.barrier()?;
        k.rope_half(
            batch,
            c.q.view(),
            last_pos_buf,
            cos_v,
            sin_v,
            b_u32,
            n_heads as u32,
            hd as u32,
        )?;
        batch.barrier()?;

        // 2. Concurrent per-sequence prefix_bidir_sdpa (q_len = 1 attending to sequence's KV slice)
        for (bi, seq) in seqs.iter().enumerate() {
            let q_sl = c.q.slice(bi * q_dim * 2, q_dim * 2)?;
            let k_sl = k_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let v_sl = v_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let o_sl = c.attn_out.slice(bi * q_dim * 2, q_dim * 2)?;
            k.prefix_bidir_sdpa(
                batch,
                q_sl,
                k_sl,
                v_sl,
                o_sl,
                PrefixBidirSdpaParams {
                    q_len: 1,
                    kv_len: seq.seq_len as u32,
                    n_heads: n_heads as u32,
                    kv_heads: kv_h as u32,
                    head_dim: hd as u32,
                    split: 0,
                    scale: 1.0,
                    _pad: 0,
                },
            )?;
        }
        batch.barrier()?;

        // 3. o_proj + LoRA_o + post_attention_layernorm + residual -> h1 on [B, D]
        k.linear_weight_fwd(
            batch,
            c.attn_out.view(),
            &layer.o_proj,
            c.o_raw.view(),
            b_u32,
            d as u32,
            q_dim as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                c.attn_out.view(),
                &[(lora.o.as_ref(), 0)],
                c.o_raw.view(),
                batch_size,
                d,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.rmsnorm(
            batch,
            c.o_raw.view(),
            Some(layer.post_attention_layernorm.view()),
            ts.tmp_d.view(),
            b_u32,
            d as u32,
            eps,
        )?;
        k.scatter_rows(batch, c.h_in.view(), c.h1.view(), b_u32, d as u32, 0)?;
        batch.barrier()?;
        k.residual_add_scaled(
            batch,
            c.h1.view(),
            ts.tmp_d.view(),
            (batch_size * d) as u32,
            1.0,
        )?;
        batch.barrier()?;

        // 4. MLP on [B, D]
        k.rmsnorm(
            batch,
            c.h1.view(),
            Some(layer.pre_feedforward_layernorm.view()),
            c.n2.view(),
            b_u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;
        k.linear_weight_fwd(
            batch,
            c.n2.view(),
            &layer.gate_up_proj,
            c.gate_up.view(),
            b_u32,
            (inter * 2) as u32,
            d as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                c.n2.view(),
                &[(lora.gate.as_ref(), 0), (lora.up.as_ref(), inter)],
                c.gate_up.view(),
                batch_size,
                inter * 2,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.geglu_split(
            batch,
            c.gate_up.view(),
            c.ff_mid.view(),
            b_u32,
            inter as u32,
        )?;
        batch.barrier()?;
        k.linear_weight_fwd(
            batch,
            c.ff_mid.view(),
            &layer.down_proj,
            c.down_raw.view(),
            b_u32,
            d as u32,
            inter as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                c.ff_mid.view(),
                &[(lora.down.as_ref(), 0)],
                c.down_raw.view(),
                batch_size,
                d,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.rmsnorm(
            batch,
            c.down_raw.view(),
            Some(layer.post_feedforward_layernorm.view()),
            ts.tmp_d.view(),
            b_u32,
            d as u32,
            eps,
        )?;
        k.scatter_rows(batch, c.h1.view(), c.h2.view(), b_u32, d as u32, 0)?;
        batch.barrier()?;
        k.residual_add_scaled(
            batch,
            c.h2.view(),
            ts.tmp_d.view(),
            (batch_size * d) as u32,
            1.0,
        )?;
        batch.barrier()?;

        // 5. PLE + layer_scalar on [B, D]
        if let (Some(lple), Some(sliced_ple), Some(pg_raw), Some(pg_act), Some(p_proj)) = (
            &layer.ple,
            ts.ple_sliced.as_ref(),
            c.pg_raw.as_ref(),
            c.pg_act.as_ref(),
            c.p_proj.as_ref(),
        ) {
            let ple_in =
                sliced_ple.slice(l * batch_size * ple_dim * 2, batch_size * ple_dim * 2)?;
            k.linear_weight_fwd(
                batch,
                c.h2.view(),
                &lple.input_gate,
                pg_raw.view(),
                b_u32,
                ple_dim as u32,
                d as u32,
            )?;
            batch.barrier()?;
            k.geglu_mul(
                batch,
                pg_raw.view(),
                ple_in,
                pg_act.view(),
                (batch_size * ple_dim) as u32,
            )?;
            batch.barrier()?;
            k.linear_weight_fwd(
                batch,
                pg_act.view(),
                &lple.projection,
                p_proj.view(),
                b_u32,
                d as u32,
                ple_dim as u32,
            )?;
            batch.barrier()?;
            k.rmsnorm(
                batch,
                p_proj.view(),
                Some(lple.post_norm.view()),
                ts.tmp_d.view(),
                b_u32,
                d as u32,
                eps,
            )?;
            k.scatter_rows(batch, c.h2.view(), B::reborrow(h_out), b_u32, d as u32, 0)?;
            batch.barrier()?;
            k.residual_add_scaled(
                batch,
                h_out,
                ts.tmp_d.view(),
                (batch_size * d) as u32,
                layer.layer_scalar,
            )?;
            batch.barrier()?;
        } else {
            k.scatter_rows(batch, c.h2.view(), B::reborrow(h_out), b_u32, d as u32, 0)?;
            batch.barrier()?;
            if (layer.layer_scalar - 1.0).abs() > 0.0 {
                k.scale_inplace(batch, h_out, (batch_size * d) as u32, layer.layer_scalar)?;
                batch.barrier()?;
            }
        }
        Ok(())
    }

    /// Runs backward for KV-shared layer `l >= first_shared` on `[B, D]` (zero recompute),
    /// updating `dh_sliced` in place and accumulating FP32 `dK_shared / dV_shared` + LoRA grads.
    #[allow(clippy::cast_possible_truncation)]
    fn encode_shared_layer_backward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        last_pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        need_kv_grads: bool,
    ) -> Result<()> {
        let batch_size = seqs.len();
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let layer = &self.model.layers[l];
        let lora = &self.layers[l];
        let k = &self.model.kernels;
        let train = k.train_ops();
        let ts = &self.scratch;
        let c = &ts.shared_caches[l - first_shared];
        let scale = self.config.scale();

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };
        let hd = layer.head_dim;
        let kv_h = layer.kv_heads;
        let q_dim = n_heads * hd;
        let kv_dim = kv_h * hd;
        let inter = layer.inter_dim;

        // 1. Undo layer_scalar + PLE + MLP + o_proj backward -> `d_attn_out[B, q_dim]`
        let ple_in_opt = ts
            .ple_sliced
            .as_ref()
            .map(|b| b.slice(l * batch_size * ple_dim * 2, batch_size * ple_dim * 2))
            .transpose()?;
        self.encode_ple_mlp_oproj_backward(
            batch,
            layer,
            lora,
            ts.dh_sliced.view(),
            c.h1.view(),
            c.n2.view(),
            c.gate_up.view(),
            c.ff_mid.view(),
            c.down_raw.view(),
            c.attn_out.view(),
            c.o_raw.view(),
            ple_in_opt,
            c.pg_raw.as_ref().map(DeviceBuffer::view),
            c.pg_act.as_ref().map(DeviceBuffer::view),
            c.p_proj.as_ref().map(DeviceBuffer::view),
            batch_size,
            inter,
            q_dim,
            scale,
        )?;

        // 2. Concurrent per-sequence SDPA backward (q_len = 1, accumulate_kv = 1)
        let (cos_v, sin_v, k_src_buf, v_src_buf, dk_dst_buf, dv_dst_buf) = match layer.attn_type {
            LayerAttentionType::SlidingAttention => (
                self.rope.sl_cos.view(),
                self.rope.sl_sin.view(),
                &ts.shared_sl_k,
                &ts.shared_sl_v,
                &ts.dk_shared_sl_f32,
                &ts.dv_shared_sl_f32,
            ),
            LayerAttentionType::FullAttention => (
                self.rope.fl_cos.view(),
                self.rope.fl_sin.view(),
                &ts.shared_fl_k,
                &ts.shared_fl_v,
                &ts.dk_shared_fl_f32,
                &ts.dv_shared_fl_f32,
            ),
        };
        for (bi, seq) in seqs.iter().enumerate() {
            let sdpa_p = SdpaBwdParams {
                q_len: 1,
                kv_len: seq.seq_len as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_h as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::FullBidir as u32,
                split_or_window: 0,
                accumulate_kv: 1,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let q_sl = c.q.slice(bi * q_dim * 2, q_dim * 2)?;
            let k_sl = k_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let v_sl = v_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let o_sl = c.attn_out.slice(bi * q_dim * 2, q_dim * 2)?;
            let do_sl = ts.d_attn_out.slice(bi * q_dim * 2, q_dim * 2)?;
            let dq_sl = ts.d_q.slice(bi * q_dim * 2, q_dim * 2)?;
            let lse_sl = ts.lse_f32.slice(bi * n_heads * 4, n_heads * 4)?;
            let del_sl = ts.delta_f32.slice(bi * n_heads * 4, n_heads * 4)?;
            train.sdpa_bwd_dq_lse_bf16(
                batch, q_sl, k_sl, v_sl, o_sl, do_sl, dq_sl, lse_sl, del_sl, &sdpa_p,
            )?;
        }
        batch.barrier()?;
        if need_kv_grads {
            for (bi, seq) in seqs.iter().enumerate() {
                let sdpa_p = SdpaBwdParams {
                    q_len: 1,
                    kv_len: seq.seq_len as u32,
                    n_heads: n_heads as u32,
                    kv_heads: kv_h as u32,
                    head_dim: hd as u32,
                    mask_mode: SdpaMaskMode::FullBidir as u32,
                    split_or_window: 0,
                    accumulate_kv: 1,
                    scale: 1.0,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let q_sl = c.q.slice(bi * q_dim * 2, q_dim * 2)?;
                let k_sl =
                    k_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
                let v_sl =
                    v_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
                let do_sl = ts.d_attn_out.slice(bi * q_dim * 2, q_dim * 2)?;
                let lse_sl = ts.lse_f32.slice(bi * n_heads * 4, n_heads * 4)?;
                let del_sl = ts.delta_f32.slice(bi * n_heads * 4, n_heads * 4)?;
                let dk_sl =
                    dk_dst_buf.slice(seq.row_offset * kv_dim * 4, seq.seq_len * kv_dim * 4)?;
                let dv_sl =
                    dv_dst_buf.slice(seq.row_offset * kv_dim * 4, seq.seq_len * kv_dim * 4)?;
                train.sdpa_bwd_dkv_bf16(
                    batch, q_sl, k_sl, v_sl, do_sl, lse_sl, del_sl, dk_sl, dv_sl, &sdpa_p,
                )?;
            }
        }

        // 3. Inverse RoPE -> q_norm backward -> q_proj + LoRA_q backward -> input_layernorm bwd
        train.rope_bwd_bf16(
            batch,
            ts.d_q.view(),
            last_pos_buf,
            cos_v,
            sin_v,
            ts.d_q_normed.view(),
            batch_size,
            n_heads,
            hd,
        )?;
        batch.barrier()?;
        train.rmsnorm_bwd_bf16(
            batch,
            c.q_raw.view(),
            layer.q_norm.view(),
            ts.d_q_normed.view(),
            ts.d_q_raw.view(),
            batch_size * n_heads,
            hd,
            true,
            eps,
            0.0,
        )?;
        batch.barrier()?;
        k.linear_weight_bwd(
            batch,
            ts.d_q_raw.view(),
            q_proj,
            ts.d_n.view(),
            batch_size,
            q_dim,
            d,
            1.0,
            0.0,
        )?;
        if let Some(lp) = &lora.q {
            // Base q_proj GEMM and LoRA u = n1 @ A^T are independent; barrier inside
            // encode_lora_backward synchronizes both before d_n += du @ A.
            self.encode_lora_backward(
                batch,
                c.n1.view(),
                ts.d_q_raw.view(),
                lp,
                ts.d_n.view(),
                batch_size,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        train.rmsnorm_bwd_bf16(
            batch,
            c.h_in.view(),
            layer.input_layernorm.view(),
            ts.d_n.view(),
            ts.dh_sliced.view(),
            batch_size,
            d,
            true,
            eps,
            1.0,
        )?;
        batch.barrier()?;
        Ok(())
    }

    /// Runs exact backward for layer `l < first_shared` on packed `[total_s, D]`, folding any
    /// accumulated FP32 shared KV gradients at anchor layers. Reads directly from `ts.ns_caches[l]`
    /// when `use_ns_cache` is `true` (zero recomputation), otherwise recomputes from
    /// `layer_inputs[l]`.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer_backward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        total_s: usize,
        propagate_dh: bool,
        use_ns_cache: bool,
    ) -> Result<()> {
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let layer = &self.model.layers[l];
        let lora = &self.layers[l];
        let k = &self.model.kernels;
        let train = k.train_ops();
        let ts = &self.scratch;
        let scale = self.config.scale();

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let hd = layer.head_dim;
        let kv_h = layer.kv_heads;
        let q_dim = n_heads * hd;
        let kv_dim = kv_h * hd;
        let qkv_dim = q_dim + if *k_eq_v { kv_dim } else { 2 * kv_dim };
        let inter = layer.inter_dim;
        let s_u32 = total_s as u32;

        // 1. Recompute layer `l` forward intermediates ONLY when not cached!
        if !use_ns_cache {
            self.encode_non_shared_layer_forward(
                batch,
                l,
                ts.layer_inputs[l].view(),
                None,
                B::reborrow(pos_buf),
                seqs,
                total_s,
                false,
                false,
                true,
            )?;
        }
        let acts = if use_ns_cache {
            &ts.ns_caches[l]
        } else {
            &ts.ns_scratch
        };
        let (k_src_buf, v_src_buf) = if use_ns_cache && layer.stores_shared_kv {
            match layer.attn_type {
                LayerAttentionType::SlidingAttention => (&ts.shared_sl_k, &ts.shared_sl_v),
                LayerAttentionType::FullAttention => (&ts.shared_fl_k, &ts.shared_fl_v),
            }
        } else {
            (&acts.k, &acts.v)
        };

        // 2. Undo layer_scalar + PLE + MLP + o_proj backward -> `d_attn_out[total_s, q_dim]`
        let ple_in_opt = ts
            .ple_layer_major
            .as_ref()
            .map(|b| b.slice(l * total_s * ple_dim * 2, total_s * ple_dim * 2))
            .transpose()?;
        self.encode_ple_mlp_oproj_backward(
            batch,
            layer,
            lora,
            ts.dh_full.view(),
            acts.h1.view(),
            acts.n2.view(),
            acts.gate_up.view(),
            acts.ff_mid.view(),
            acts.down_raw.view(),
            acts.attn_out.view(),
            acts.o_raw.view(),
            ple_in_opt,
            acts.pg_raw.as_ref().map(DeviceBuffer::view),
            acts.pg_act.as_ref().map(DeviceBuffer::view),
            acts.p_proj.as_ref().map(DeviceBuffer::view),
            total_s,
            inter,
            q_dim,
            scale,
        )?;

        // 3. Packed varlen SDPA backward (concurrent across sequences, folding into shared KV!)
        let (cos_v, sin_v) = match layer.attn_type {
            LayerAttentionType::SlidingAttention => {
                (self.rope.sl_cos.view(), self.rope.sl_sin.view())
            }
            LayerAttentionType::FullAttention => (self.rope.fl_cos.view(), self.rope.fl_sin.view()),
        };
        let (dk_dst_buf, dv_dst_buf, acc_kv) = if layer.stores_shared_kv {
            match layer.attn_type {
                LayerAttentionType::SlidingAttention => {
                    (&ts.dk_shared_sl_f32, &ts.dv_shared_sl_f32, 1_u32)
                }
                LayerAttentionType::FullAttention => {
                    (&ts.dk_shared_fl_f32, &ts.dv_shared_fl_f32, 1_u32)
                }
            }
        } else {
            (&ts.dk_tmp_f32, &ts.dv_tmp_f32, 0_u32)
        };
        for seq in seqs {
            let sdpa_p = SdpaBwdParams {
                q_len: seq.seq_len as u32,
                kv_len: seq.seq_len as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_h as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::PrefixBidir as u32,
                split_or_window: seq.state_len as u32,
                accumulate_kv: acc_kv,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let q_sl = acts
                .q
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let k_sl = k_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let v_sl = v_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let o_sl = acts
                .attn_out
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let do_sl = ts
                .d_attn_out
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let dq_sl = ts
                .d_q
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let lse_sl = ts
                .lse_f32
                .slice(seq.row_offset * n_heads * 4, seq.seq_len * n_heads * 4)?;
            let del_sl = ts
                .delta_f32
                .slice(seq.row_offset * n_heads * 4, seq.seq_len * n_heads * 4)?;
            train.sdpa_bwd_dq_lse_bf16(
                batch, q_sl, k_sl, v_sl, o_sl, do_sl, dq_sl, lse_sl, del_sl, &sdpa_p,
            )?;
        }
        batch.barrier()?;
        for seq in seqs {
            let sdpa_p = SdpaBwdParams {
                q_len: seq.seq_len as u32,
                kv_len: seq.seq_len as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_h as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::PrefixBidir as u32,
                split_or_window: seq.state_len as u32,
                accumulate_kv: acc_kv,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let q_sl = acts
                .q
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let k_sl = k_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let v_sl = v_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let do_sl = ts
                .d_attn_out
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let lse_sl = ts
                .lse_f32
                .slice(seq.row_offset * n_heads * 4, seq.seq_len * n_heads * 4)?;
            let del_sl = ts
                .delta_f32
                .slice(seq.row_offset * n_heads * 4, seq.seq_len * n_heads * 4)?;
            let dk_sl = dk_dst_buf.slice(seq.row_offset * kv_dim * 4, seq.seq_len * kv_dim * 4)?;
            let dv_sl = dv_dst_buf.slice(seq.row_offset * kv_dim * 4, seq.seq_len * kv_dim * 4)?;
            train.sdpa_bwd_dkv_bf16(
                batch, q_sl, k_sl, v_sl, do_sl, lse_sl, del_sl, dk_sl, dv_sl, &sdpa_p,
            )?;
        }
        batch.barrier()?;

        // 4. Fused QKV inverse-RoPE + q_norm / k_norm / v_norm backward -> d_qkv[total_s, qkv_dim]
        k.qkv_norm_rope_split_bwd(
            batch,
            acts.qkv.view(),
            layer.q_norm.view(),
            k_norm.view(),
            pos_buf,
            cos_v,
            sin_v,
            ts.d_q.view(),
            dk_dst_buf.view(),
            dv_dst_buf.view(),
            ts.d_qkv.view(),
            QkvNormRopeSplitParams {
                s: s_u32,
                n_heads: n_heads as u32,
                kv_heads: kv_h as u32,
                head_dim: hd as u32,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        // 5. Base qkv_proj backward + pipelined LoRA_{q, k, v} backward -> d_n[total_s, D]
        k.linear_weight_bwd(
            batch,
            ts.d_qkv.view(),
            qkv_proj,
            ts.d_n.view(),
            total_s,
            qkv_dim,
            d,
            1.0,
            0.0,
        )?;
        self.encode_lora_backward_sliced_overlapped(
            batch,
            acts.n1.view(),
            ts.d_qkv.view(),
            &[
                (lora.q.as_ref(), 0, q_dim),
                (lora.k.as_ref(), q_dim, kv_dim),
                (lora.v.as_ref(), q_dim + kv_dim, kv_dim),
            ],
            ts.d_n.view(),
            total_s,
            qkv_dim,
            scale,
        )?;

        // 6. input_layernorm backward accumulated directly into dh_full[S, D]
        if propagate_dh {
            train.rmsnorm_bwd_bf16(
                batch,
                ts.layer_inputs[l].view(),
                layer.input_layernorm.view(),
                ts.d_n.view(),
                ts.dh_full.view(),
                total_s,
                d,
                true,
                eps,
                1.0,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    /// Shared backward helper for the post-attention block:
    /// `layer_scalar` -> PLE -> `post_ff_norm` -> `down_proj` -> `geglu_split` -> `gate_up_proj`
    /// -> `pre_ff_norm` -> `post_attn_norm` -> `o_proj` (outputs `ts.d_attn_out` and updates `dh`
    /// to $\partial L / \partial h_{\text{in}}$'s residual branch).
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_ple_mlp_oproj_backward(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        lora: &LayerLora<B>,
        dh: B::View<'_>,
        h1: B::View<'_>,
        n2: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        down_raw: B::View<'_>,
        attn_out: B::View<'_>,
        o_raw: B::View<'_>,
        ple_in_opt: Option<B::View<'_>>,
        pg_raw_opt: Option<B::View<'_>>,
        pg_act_opt: Option<B::View<'_>>,
        p_proj_opt: Option<B::View<'_>>,
        seq_len: usize,
        inter: usize,
        q_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let k = &self.model.kernels;
        let train = k.train_ops();
        let ts = &self.scratch;

        // 1. Undo layer_scalar
        if (layer.layer_scalar - 1.0).abs() > 0.0 {
            k.scale_inplace(
                batch,
                B::reborrow(dh),
                (seq_len * d) as u32,
                layer.layer_scalar,
            )?;
            batch.barrier()?;
        }

        // 2. PLE backward (frozen PLE weights, accumulates d_h2 directly into `dh`)
        if let (
            Some(lple),
            Some(ple_in),
            Some(pg_raw),
            Some(pg_act),
            Some(p_proj),
            Some(d_pg_act),
            Some(d_pg_raw),
        ) = (
            &layer.ple,
            ple_in_opt,
            pg_raw_opt,
            pg_act_opt,
            p_proj_opt,
            ts.d_pg_act.as_ref(),
            ts.d_pg_raw.as_ref(),
        ) {
            train.rmsnorm_bwd_bf16(
                batch,
                p_proj,
                lple.post_norm.view(),
                B::reborrow(dh),
                ts.d_tmp_d.view(),
                seq_len,
                d,
                true,
                eps,
                0.0,
            )?;
            batch.barrier()?;
            k.linear_weight_bwd(
                batch,
                ts.d_tmp_d.view(),
                &lple.projection,
                d_pg_act.view(),
                seq_len,
                d,
                ple_dim,
                1.0,
                0.0,
            )?;
            batch.barrier()?;
            k.ple_gate_bwd(
                batch,
                pg_raw,
                ple_in,
                d_pg_act.view(),
                d_pg_raw.view(),
                (seq_len * ple_dim) as u32,
            )?;
            batch.barrier()?;
            k.linear_weight_bwd(
                batch,
                d_pg_raw.view(),
                &lple.input_gate,
                B::reborrow(dh),
                seq_len,
                ple_dim,
                d,
                1.0,
                1.0,
            )?;
            batch.barrier()?;
            // Silence unused warning on pg_act (kept in cache for future PLE-LoRA extension)
            let _ = pg_act;
        }

        // 3. post_feedforward_layernorm -> down_proj + LoRA_down
        train.rmsnorm_bwd_bf16(
            batch,
            down_raw,
            layer.post_feedforward_layernorm.view(),
            B::reborrow(dh),
            ts.d_tmp_d.view(),
            seq_len,
            d,
            true,
            eps,
            0.0,
        )?;
        batch.barrier()?;
        k.linear_weight_bwd(
            batch,
            ts.d_tmp_d.view(),
            &layer.down_proj,
            ts.d_ff_mid.view(),
            seq_len,
            d,
            inter,
            1.0,
            0.0,
        )?;
        if let Some(lp) = &lora.down {
            // Base down_proj GEMM and LoRA u = ff_mid @ A^T run concurrently!
            self.encode_lora_backward(
                batch,
                ff_mid,
                ts.d_tmp_d.view(),
                lp,
                ts.d_ff_mid.view(),
                seq_len,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }

        // 4. geglu_split_bwd -> gate_up_proj + LoRA_{gate, up} -> pre_feedforward_layernorm bwd
        train.geglu_split_bwd_bf16(
            batch,
            gate_up,
            ts.d_ff_mid.view(),
            ts.d_gate_up.view(),
            seq_len,
            inter,
        )?;
        batch.barrier()?;
        k.linear_weight_bwd(
            batch,
            ts.d_gate_up.view(),
            &layer.gate_up_proj,
            ts.d_n.view(),
            seq_len,
            inter * 2,
            d,
            1.0,
            0.0,
        )?;
        self.encode_lora_backward_sliced_overlapped(
            batch,
            n2,
            ts.d_gate_up.view(),
            &[
                (lora.gate.as_ref(), 0, inter),
                (lora.up.as_ref(), inter, inter),
            ],
            ts.d_n.view(),
            seq_len,
            inter * 2,
            scale,
        )?;
        train.rmsnorm_bwd_bf16(
            batch,
            h1,
            layer.pre_feedforward_layernorm.view(),
            ts.d_n.view(),
            B::reborrow(dh),
            seq_len,
            d,
            true,
            eps,
            1.0,
        )?;
        batch.barrier()?;

        // 5. post_attention_layernorm -> o_proj + LoRA_o -> `ts.d_attn_out`
        train.rmsnorm_bwd_bf16(
            batch,
            o_raw,
            layer.post_attention_layernorm.view(),
            dh,
            ts.d_tmp_d.view(),
            seq_len,
            d,
            true,
            eps,
            0.0,
        )?;
        batch.barrier()?;
        k.linear_weight_bwd(
            batch,
            ts.d_tmp_d.view(),
            &layer.o_proj,
            ts.d_attn_out.view(),
            seq_len,
            d,
            q_dim,
            1.0,
            0.0,
        )?;
        if let Some(lp) = &lora.o {
            self.encode_lora_backward(
                batch,
                attn_out,
                ts.d_tmp_d.view(),
                lp,
                ts.d_attn_out.view(),
                seq_len,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        Ok(())
    }

    /// Pipelined forward LoRA delta for one or more projections sharing input `x` and writing
    /// disjoint column slices of `dst` (`clade:RES-233`, P2 barrier elimination):
    ///
    /// - Launches the first active adapter's `lora_u = x @ A^T` **before** the post-base-GEMM
    ///   barrier so it executes concurrently with the base projection (`dst` vs `ts.lora_u`).
    /// - Overlaps each `add_cols_bf16` write to `dst` with the next adapter's `lora_u = x @ A^T`
    ///   (`ts.lora_u` is no longer read once `sub_buf = lora_u @ B^T` finishes).
    /// - Always ends with a barrier so `dst` is ready for the consumer kernel.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_lora_add_overlapped(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        adapters: &[(Option<&LoraParam<B>>, usize)],
        dst: B::View<'_>,
        m: usize,
        full_cols: usize,
        scale: f32,
    ) -> Result<()> {
        let Some(first) = adapters
            .iter()
            .find_map(|&(opt, off)| opt.map(|p| (p, off)))
        else {
            batch.barrier()?;
            return Ok(());
        };
        let mut active = [first; 3];
        let mut count = 0_usize;
        for &(opt, off) in adapters {
            if let Some(lp) = opt {
                active[count] = (lp, off);
                count += 1;
            }
        }
        let active = &active[..count];
        let k = &self.model.kernels;
        let ts = &self.scratch;

        // Overlap first adapter's `u = x @ A^T` with the just-encoded base projection!
        let (first_lp, _) = active[0];
        k.linear_bf16(
            batch,
            B::reborrow(x),
            first_lp.a_bf16.view(),
            ts.lora_u.view(),
            m as u32,
            first_lp.rank as u32,
            first_lp.in_dim as u32,
        )?;
        batch.barrier()?;

        for (idx, &(lp, col_off)) in active.iter().enumerate() {
            k.linear_bf16(
                batch,
                ts.lora_u.view(),
                lp.b_bf16.view(),
                ts.sub_buf.view(),
                m as u32,
                lp.out_dim as u32,
                lp.rank as u32,
            )?;
            batch.barrier()?;
            k.add_cols_bf16(
                batch,
                B::reborrow(dst),
                ts.sub_buf.view(),
                m as u32,
                full_cols as u32,
                lp.out_dim as u32,
                col_off as u32,
                scale,
            )?;
            if idx + 1 < active.len() {
                let (next_lp, _) = active[idx + 1];
                k.linear_bf16(
                    batch,
                    B::reborrow(x),
                    next_lp.a_bf16.view(),
                    ts.lora_u.view(),
                    m as u32,
                    next_lp.rank as u32,
                    next_lp.in_dim as u32,
                )?;
            }
            batch.barrier()?;
        }
        Ok(())
    }

    /// Pipelined backward LoRA update for sliced fused projections (`qkv_proj` or `gate_up_proj`,
    /// `clade:RES-233`, P2 barrier elimination):
    ///
    /// - Overlaps the first active adapter's `extract_cols_bf16` (`sub_buf`) and `lora_u = x @ A^T`
    ///   with the just-encoded base `linear_weight_bwd` (`dx`) before a single barrier.
    /// - Overlaps `dA` + `dx += du @ A` of adapter `i` with `extract_cols_bf16` + `lora_u` of
    ///   adapter `i + 1` (`sub_buf` and `lora_u` are dead once `dB` and `du` finish).
    /// - Cuts per-layer barriers by 38%–42% with zero extra scratch memory.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_lora_backward_sliced_overlapped(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dy_full: B::View<'_>,
        adapters: &[(Option<&LoraParam<B>>, usize, usize)],
        dx: B::View<'_>,
        m: usize,
        full_cols: usize,
        scale: f32,
    ) -> Result<()> {
        let Some(first) = adapters
            .iter()
            .find_map(|&(opt, off, cols)| opt.map(|p| (p, off, cols)))
        else {
            batch.barrier()?;
            return Ok(());
        };
        let mut active = [first; 3];
        let mut count = 0_usize;
        for &(opt, off, cols) in adapters {
            if let Some(lp) = opt {
                active[count] = (lp, off, cols);
                count += 1;
            }
        }
        let active = &active[..count];
        let k = &self.model.kernels;
        let train = k.train_ops();
        let ts = &self.scratch;
        let m_u32 = m as u32;

        // Overlap first adapter's `extract_cols` (sub_buf) + `u = x @ A^T` (lora_u) with base bwd
        // (dx)
        let (first_lp, first_off, first_cols) = active[0];
        k.extract_cols_bf16(
            batch,
            B::reborrow(dy_full),
            ts.sub_buf.view(),
            m_u32,
            full_cols as u32,
            first_cols as u32,
            first_off as u32,
        )?;
        k.linear_bf16(
            batch,
            B::reborrow(x),
            first_lp.a_bf16.view(),
            ts.lora_u.view(),
            m_u32,
            first_lp.rank as u32,
            first_lp.in_dim as u32,
        )?;
        batch.barrier()?;

        for (idx, &(lp, _, _)) in active.iter().enumerate() {
            // dB += scale * sub_buf^T @ lora_u, and du = scale * sub_buf @ B
            train.bf16_gemm_tn_f32(
                batch,
                ts.sub_buf.view(),
                ts.lora_u.view(),
                lp.b_grad.view(),
                lp.out_dim,
                m,
                lp.rank,
                scale,
                1.0,
                false,
            )?;
            train.bf16_gemm_nn(
                batch,
                ts.sub_buf.view(),
                lp.b_bf16.view(),
                ts.lora_du.view(),
                m,
                lp.out_dim,
                lp.rank,
                scale,
                0.0,
                false,
            )?;
            batch.barrier()?;

            // dA += du^T @ x, dx += du @ A, AND concurrently prepare next adapter's sub_buf +
            // lora_u!
            train.bf16_gemm_tn_f32(
                batch,
                ts.lora_du.view(),
                B::reborrow(x),
                lp.a_grad.view(),
                lp.rank,
                m,
                lp.in_dim,
                1.0,
                1.0,
                false,
            )?;
            train.bf16_gemm_nn(
                batch,
                ts.lora_du.view(),
                lp.a_bf16.view(),
                B::reborrow(dx),
                m,
                lp.rank,
                lp.in_dim,
                1.0,
                1.0,
                false,
            )?;
            if idx + 1 < active.len() {
                let (next_lp, next_off, next_cols) = active[idx + 1];
                k.extract_cols_bf16(
                    batch,
                    B::reborrow(dy_full),
                    ts.sub_buf.view(),
                    m_u32,
                    full_cols as u32,
                    next_cols as u32,
                    next_off as u32,
                )?;
                k.linear_bf16(
                    batch,
                    B::reborrow(x),
                    next_lp.a_bf16.view(),
                    ts.lora_u.view(),
                    m_u32,
                    next_lp.rank as u32,
                    next_lp.in_dim as u32,
                )?;
            }
            batch.barrier()?;
        }
        Ok(())
    }

    /// Backward LoRA update for `y_sub = ... + scale * (x @ A^T) @ B^T`:
    /// - Accumulates FP32 `dB += scale * dy^T @ u` and `dA += du^T @ x`
    /// - Accumulates BF16 `dx += du @ A` (`beta = 1.0`).
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_lora_backward(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dy: B::View<'_>,
        lp: &LoraParam<B>,
        dx: B::View<'_>,
        m: usize,
        scale: f32,
    ) -> Result<()> {
        let k = &self.model.kernels;
        let train = k.train_ops();
        let ts = &self.scratch;

        // u[m, r] = x[m, in] @ A[r, in]^T
        k.linear_bf16(
            batch,
            B::reborrow(x),
            lp.a_bf16.view(),
            ts.lora_u.view(),
            m as u32,
            lp.rank as u32,
            lp.in_dim as u32,
        )?;
        batch.barrier()?;

        // dB_f32[out, r] += scale * dy[m, out]^T @ u[m, r]
        train.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dy),
            ts.lora_u.view(),
            lp.b_grad.view(),
            lp.out_dim,
            m,
            lp.rank,
            scale,
            1.0,
            false,
        )?;
        // du[m, r] = scale * dy[m, out] @ B[out, r]
        train.bf16_gemm_nn(
            batch,
            dy,
            lp.b_bf16.view(),
            ts.lora_du.view(),
            m,
            lp.out_dim,
            lp.rank,
            scale,
            0.0,
            false,
        )?;
        batch.barrier()?;

        // dA_f32[r, in] += du[m, r]^T @ x[m, in]
        train.bf16_gemm_tn_f32(
            batch,
            ts.lora_du.view(),
            x,
            lp.a_grad.view(),
            lp.rank,
            m,
            lp.in_dim,
            1.0,
            1.0,
            false,
        )?;
        // dx[m, in] += du[m, r] @ A[r, in]
        train.bf16_gemm_nn(
            batch,
            ts.lora_du.view(),
            lp.a_bf16.view(),
            dx,
            m,
            lp.rank,
            lp.in_dim,
            1.0,
            1.0,
            false,
        )?;
        batch.barrier()?;
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn read_bf16_matrix_bytes(
        &self,
        buf: &B::Buffer,
        rows: usize,
        cols_bf16: usize,
    ) -> Result<Vec<u8>> {
        let len_bytes = rows * cols_bf16 * 2;
        if let Ok(slice) = buf.as_bytes() {
            return Ok(slice[..len_bytes].to_vec());
        }
        let dev = self.model.dev.as_ref();
        let staging = dev.alloc_buffer(len_bytes, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        self.model.kernels.scatter_rows(
            &mut batch,
            buf.view(),
            staging.view(),
            rows as u32,
            cols_bf16 as u32,
            0,
        )?;
        batch.commit_and_wait()?;
        Ok(staging.as_bytes()?[..len_bytes].to_vec())
    }
}

fn validate_example(ex: &LoraExample) -> Result<()> {
    if ex.question_ids.is_empty() {
        return Err(StrandsDeciderError::InvalidRequest(
            "LoraExample.question_ids must not be empty".to_owned(),
        ));
    }
    if ex.num_options < 2 || ex.num_options > MAX_CODES {
        return Err(StrandsDeciderError::InvalidRequest(format!(
            "LoraExample.num_options must be in 2..={MAX_CODES}, got {}",
            ex.num_options
        )));
    }
    if ex.target >= ex.num_options {
        return Err(StrandsDeciderError::InvalidRequest(format!(
            "LoraExample.target ({}) >= num_options ({})",
            ex.target, ex.num_options
        )));
    }
    Ok(())
}

#[allow(clippy::type_complexity, clippy::cast_possible_truncation)]
fn pack_examples(
    examples: &[&LoraExample],
) -> Result<(
    Vec<PackedSeq>,
    usize,
    usize,
    usize,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
)> {
    if examples.is_empty() {
        return Err(StrandsDeciderError::InvalidRequest(
            "batch examples must be non-empty".to_owned(),
        ));
    }
    let v_opts = examples[0].num_options;
    let mut total_s = 0_usize;
    let mut max_seq = 0_usize;
    for (bi, &ex) in examples.iter().enumerate() {
        validate_example(ex)?;
        if ex.num_options != v_opts {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "batch example {bi} num_options ({}) != batch[0] ({v_opts})",
                ex.num_options
            )));
        }
        let s = ex.seq_len();
        total_s += s;
        max_seq = max_seq.max(s);
    }

    let mut seqs = Vec::with_capacity(examples.len());
    let mut all_ids = Vec::with_capacity(total_s);
    let mut pos_all = Vec::with_capacity(total_s);
    let mut last_rows = Vec::with_capacity(examples.len());
    let mut last_pos = Vec::with_capacity(examples.len());
    let mut offset = 0_usize;
    for &ex in examples {
        let s = ex.seq_len();
        all_ids.extend_from_slice(&ex.state_ids);
        all_ids.extend_from_slice(&ex.question_ids);
        pos_all.extend(0..s as u32);
        last_rows.push((offset + s - 1) as u32);
        last_pos.push((s - 1) as u32);
        seqs.push(PackedSeq {
            row_offset: offset,
            seq_len: s,
            state_len: ex.state_ids.len(),
        });
        offset += s;
    }
    Ok((
        seqs, total_s, max_seq, v_opts, all_ids, pos_all, last_rows, last_pos,
    ))
}

fn read_f32_slice<B: Backend>(buf: &B::Buffer, count: usize) -> Result<Vec<f32>> {
    let bytes = buf.as_bytes()?;
    if bytes.len() < count * 4 {
        return Err(StrandsDeciderError::Config(format!(
            "host scalar buffer smaller than {} bytes",
            count * 4
        )));
    }
    Ok(bytes[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn decode_peft_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<(Vec<f32>, Vec<bf16>)> {
    let view = st.tensor(name).map_err(|e| StrandsDeciderError::Weight {
        name: name.to_owned(),
        reason: e.to_string(),
    })?;
    if view.shape() != expected_shape {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("expected shape {expected_shape:?}, got {:?}", view.shape()),
        });
    }
    match view.dtype() {
        StDtype::BF16 => {
            let mut f32_out = Vec::with_capacity(view.data().len() / 2);
            let mut bf16_out = Vec::with_capacity(view.data().len() / 2);
            for &b in view.data().as_chunks::<2>().0 {
                let v = bf16::from_le_bytes(b);
                f32_out.push(v.to_f32());
                bf16_out.push(v);
            }
            Ok((f32_out, bf16_out))
        }
        StDtype::F16 => {
            let mut f32_out = Vec::with_capacity(view.data().len() / 2);
            let mut bf16_out = Vec::with_capacity(view.data().len() / 2);
            for &b in view.data().as_chunks::<2>().0 {
                let v = half::f16::from_le_bytes(b).to_f32();
                f32_out.push(v);
                bf16_out.push(bf16::from_f32(v));
            }
            Ok((f32_out, bf16_out))
        }
        StDtype::F32 => {
            let mut f32_out = Vec::with_capacity(view.data().len() / 4);
            let mut bf16_out = Vec::with_capacity(view.data().len() / 4);
            for &b in view.data().as_chunks::<4>().0 {
                let v = f32::from_le_bytes(b);
                f32_out.push(v);
                bf16_out.push(bf16::from_f32(v));
            }
            Ok((f32_out, bf16_out))
        }
        other => Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported LoRA tensor dtype {other:?}"),
        }),
    }
}

/// Candidate HuggingFace PEFT / native tensor key prefixes for a layer projection.
fn find_peft_pair_names(
    st: &SafeTensors<'_>,
    layer: usize,
    target: LoraTarget,
) -> Option<(String, String)> {
    let sub = target.layer_subpath();
    let prefixes = [
        format!("base_model.model.model.language_model.layers.{layer}.{sub}"),
        format!("base_model.model.model.layers.{layer}.{sub}"),
        format!("model.language_model.layers.{layer}.{sub}"),
        format!("model.layers.{layer}.{sub}"),
        format!("layers.{layer}.{sub}"),
    ];
    for prefix in prefixes {
        let a = format!("{prefix}.lora_A.weight");
        let b = format!("{prefix}.lora_B.weight");
        if st.tensor(&a).is_ok() && st.tensor(&b).is_ok() {
            return Some((a, b));
        }
    }
    None
}

fn expect_bf16_weight<'a, B: Backend>(
    lw: &'a crate::model::LinearWeight<B>,
    name: &str,
) -> Result<&'a B::Buffer> {
    match lw {
        crate::model::LinearWeight::Bf16(buf) => Ok(buf),
        crate::model::LinearWeight::Quant(_)
        | crate::model::LinearWeight::Mixed(_)
        | crate::model::LinearWeight::Marlin(_) => Err(StrandsDeciderError::Config(format!(
            "cannot merge LoRA in-place into quantized base weight '{name}'; load model with \
             BaseQuantMode::Bf16 to merge"
        ))),
    }
}

impl<B: StrandsDeciderBackend> StrandsDeciderModel<B> {
    /// Loads a standard HuggingFace PEFT / `tensa.artifact/1` LoRA adapter directory
    /// (`adapter_config.json` + `adapter_model.safetensors`, plus optional `manifest.json`
    /// BLAKE3 checksum) and fuses every adapter weight `W += (alpha / r) * B @ A` directly into
    /// the model's resident BF16 GPU weights in ONE GPU command batch (`clade:RES-233`, P3).
    ///
    /// After merging, normal inference (`decide`, `forward_token_ids`) runs at 0% LoRA latency
    /// and 0% extra VRAM overhead. Returns the number of merged `(A, B)` projection adapters.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if the adapter files are missing, corrupted, invalid,
    /// incompatible with the model's shapes, or if the model was loaded with quantized base
    /// weights.
    #[allow(clippy::disallowed_methods, clippy::too_many_lines)]
    pub fn apply_peft_adapter(&self, adapter_dir: &Path) -> Result<usize> {
        let cfg_text = std::fs::read_to_string(adapter_dir.join("adapter_config.json"))?;
        let cfg_val: serde_json::Value = serde_json::from_str(&cfg_text)?;
        let rank_u64 = cfg_val
            .get("r")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                StrandsDeciderError::Config(
                    "adapter_config.json missing positive integer field `r`".to_owned(),
                )
            })?;
        let rank = usize::try_from(rank_u64).map_err(|_| {
            StrandsDeciderError::Config(format!("adapter_config.json rank overflow: {rank_u64}"))
        })?;
        if rank == 0 || rank > 4096 {
            return Err(StrandsDeciderError::Config(format!(
                "adapter_config.json rank `r` must be in 1..=4096, got {rank}"
            )));
        }
        #[allow(clippy::cast_possible_truncation)]
        let alpha = cfg_val
            .get("lora_alpha")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| {
                StrandsDeciderError::Config(
                    "adapter_config.json missing numeric field `lora_alpha`".to_owned(),
                )
            })?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(StrandsDeciderError::Config(format!(
                "adapter_config.json `lora_alpha` must be finite and > 0, got {alpha}"
            )));
        }
        #[allow(clippy::cast_precision_loss)]
        let scale = alpha / (rank as f32);

        let st_bytes = std::fs::read(adapter_dir.join("adapter_model.safetensors"))?;
        let manifest_path = adapter_dir.join("manifest.json");
        if manifest_path.is_file() {
            let m_text = std::fs::read_to_string(&manifest_path)?;
            let m_val: serde_json::Value = serde_json::from_str(&m_text)?;
            if let Some(expected) = m_val.get("adapter_blake3").and_then(|v| v.as_str()) {
                let actual = blake3::hash(&st_bytes).to_hex().to_string();
                if actual != expected {
                    return Err(StrandsDeciderError::Weight {
                        name: "adapter_model.safetensors".to_owned(),
                        reason: format!(
                            "BLAKE3 checksum mismatch: expected {expected}, got {actual}"
                        ),
                    });
                }
            }
        }

        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| StrandsDeciderError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;

        let dev = self.dev.as_ref();
        let train = self.kernels.train_ops();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;

        struct MergeOp<'a, B: Backend> {
            dst_buf: &'a B::Buffer,
            dst_byte_offset: usize,
            dst_byte_len: usize,
            out_dim: usize,
            in_dim: usize,
            a_buf: B::Buffer,
            b_buf: B::Buffer,
        }

        #[allow(clippy::too_many_arguments)]
        fn push_merge_op<'a, B: Backend>(
            ops: &mut Vec<MergeOp<'a, B>>,
            dev: &B,
            st: &SafeTensors<'_>,
            rank: usize,
            dst_buf: &'a B::Buffer,
            dst_byte_offset: usize,
            layer: usize,
            target: LoraTarget,
            out_dim: usize,
            in_dim: usize,
        ) -> Result<()> {
            if let Some((a_name, b_name)) = find_peft_pair_names(st, layer, target) {
                let (_, a_bf16) = decode_peft_tensor(st, &a_name, &[rank, in_dim])?;
                let (_, b_bf16) = decode_peft_tensor(st, &b_name, &[out_dim, rank])?;
                let a_buf = dev.device_buffer_from_slice(&a_bf16)?;
                let b_buf = dev.device_buffer_from_slice(&b_bf16)?;
                ops.push(MergeOp {
                    dst_buf,
                    dst_byte_offset,
                    dst_byte_len: out_dim * in_dim * 2,
                    out_dim,
                    in_dim,
                    a_buf,
                    b_buf,
                });
            }
            Ok(())
        }

        let mut ops: Vec<MergeOp<'_, B>> = Vec::new();

        for (l, layer) in self.layers.iter().enumerate() {
            let hd = layer.head_dim;
            let kv_h = layer.kv_heads;
            let q_dim = n_heads * hd;
            let kv_dim = kv_h * hd;
            let inter = layer.inter_dim;

            match &layer.attn_proj {
                AttnProj::FusedQkv {
                    qkv_proj, k_eq_v, ..
                } => {
                    let has_any = find_peft_pair_names(&st, l, LoraTarget::QProj).is_some()
                        || find_peft_pair_names(&st, l, LoraTarget::KProj).is_some()
                        || (!*k_eq_v && find_peft_pair_names(&st, l, LoraTarget::VProj).is_some());
                    if has_any {
                        let w = expect_bf16_weight(qkv_proj, &format!("layers.{l}.qkv_proj"))?;
                        push_merge_op(
                            &mut ops,
                            dev,
                            &st,
                            rank,
                            w,
                            0,
                            l,
                            LoraTarget::QProj,
                            q_dim,
                            d,
                        )?;
                        push_merge_op(
                            &mut ops,
                            dev,
                            &st,
                            rank,
                            w,
                            q_dim * d * 2,
                            l,
                            LoraTarget::KProj,
                            kv_dim,
                            d,
                        )?;
                        if !*k_eq_v {
                            push_merge_op(
                                &mut ops,
                                dev,
                                &st,
                                rank,
                                w,
                                (q_dim + kv_dim) * d * 2,
                                l,
                                LoraTarget::VProj,
                                kv_dim,
                                d,
                            )?;
                        }
                    }
                }
                AttnProj::SharedQOnly { q_proj } => {
                    if find_peft_pair_names(&st, l, LoraTarget::QProj).is_some() {
                        let w = expect_bf16_weight(q_proj, &format!("layers.{l}.q_proj"))?;
                        push_merge_op(
                            &mut ops,
                            dev,
                            &st,
                            rank,
                            w,
                            0,
                            l,
                            LoraTarget::QProj,
                            q_dim,
                            d,
                        )?;
                    }
                }
            }

            if find_peft_pair_names(&st, l, LoraTarget::OProj).is_some() {
                let w = expect_bf16_weight(&layer.o_proj, &format!("layers.{l}.o_proj"))?;
                push_merge_op(
                    &mut ops,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    LoraTarget::OProj,
                    d,
                    q_dim,
                )?;
            }

            if find_peft_pair_names(&st, l, LoraTarget::GateProj).is_some()
                || find_peft_pair_names(&st, l, LoraTarget::UpProj).is_some()
            {
                let w =
                    expect_bf16_weight(&layer.gate_up_proj, &format!("layers.{l}.gate_up_proj"))?;
                push_merge_op(
                    &mut ops,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    LoraTarget::GateProj,
                    inter,
                    d,
                )?;
                push_merge_op(
                    &mut ops,
                    dev,
                    &st,
                    rank,
                    w,
                    inter * d * 2,
                    l,
                    LoraTarget::UpProj,
                    inter,
                    d,
                )?;
            }

            if find_peft_pair_names(&st, l, LoraTarget::DownProj).is_some() {
                let w = expect_bf16_weight(&layer.down_proj, &format!("layers.{l}.down_proj"))?;
                push_merge_op(
                    &mut ops,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    LoraTarget::DownProj,
                    d,
                    inter,
                )?;
            }
        }

        if ops.is_empty() {
            return Err(StrandsDeciderError::Weight {
                name: "adapter_model.safetensors".to_owned(),
                reason: "no matching LoRA adapter tensors found for this model".to_owned(),
            });
        }

        let mut batch = dev.begin_batch()?;
        for op in &ops {
            let dst = op.dst_buf.slice(op.dst_byte_offset, op.dst_byte_len)?;
            train.bf16_gemm_nn(
                &mut batch,
                op.b_buf.view(),
                op.a_buf.view(),
                dst,
                op.out_dim,
                rank,
                op.in_dim,
                scale,
                1.0,
                false,
            )?;
        }
        batch.commit_and_wait()?;
        self.clear_state_kv_cache();
        Ok(ops.len())
    }

    /// Loads a BF16 Strands Decider v2 base checkpoint from `model_dir` and immediately fuses a
    /// PEFT LoRA adapter from `adapter_dir` in-place on GPU (`clade:RES-233`, P3).
    ///
    /// # Errors
    ///
    /// Propagates model loading or PEFT adapter validation/merge errors.
    pub fn load_with_peft_adapter(
        dev: Arc<B>,
        model_dir: &Path,
        adapter_dir: &Path,
    ) -> Result<Self> {
        let model = Self::load(dev, model_dir)?;
        let _merged = model.apply_peft_adapter(adapter_dir)?;
        Ok(model)
    }
}

/// Deterministic SplitMix64 PRNG for reproducible LoRA initialization.
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}

#[cfg(all(test, any(target_os = "macos", feature = "cuda")))]
#[allow(clippy::expect_used, clippy::disallowed_methods)]
pub(crate) mod test_helpers {
    use std::{collections::BTreeMap, sync::Arc};

    use half::bf16;
    use tensa_core::Backend;
    use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

    use super::*;
    use crate::{
        codes::MAX_CODES,
        config::{
            DecisionConfig, Gemma4DeciderTextConfig, Gemma4RopeParameters, LayerAttentionType,
            RopeParams, StrandsDeciderConfig,
        },
        kernels::StrandsDeciderBackend,
        model::{
            AttnProj, BaseQuantMode, DeciderLayer, LayerPleWeights, LinearWeight, PleWeights,
            StrandsDeciderModel,
        },
    };

    #[cfg(feature = "cuda")]
    pub(crate) type TestBackend = tensa_cuda::CudaContext;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) type TestBackend = tensa_metal::MetalContext;

    pub(crate) fn open_test_backend() -> Arc<TestBackend> {
        #[cfg(feature = "cuda")]
        {
            Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("cuda context"))
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            Arc::new(tensa_metal::MetalContext::new().expect("metal context"))
        }
    }

    pub(crate) fn dummy_tokenizer() -> Tokenizer {
        Tokenizer::new(WordLevel::default())
    }

    pub(crate) fn bf16_buf<B: Backend>(dev: &B, vals: &[f64]) -> B::Buffer {
        let data: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v as f32)).collect();
        dev.device_buffer_from_slice(&data).expect("upload bf16")
    }

    pub(crate) fn rel_l2(actual: &[f32], expected: &[f64]) -> f64 {
        assert_eq!(actual.len(), expected.len());
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&a, &e) in actual.iter().zip(expected) {
            let diff = f64::from(a) - e;
            num += diff * diff;
            den += e * e;
        }
        (num / den.max(1e-24)).sqrt()
    }

    pub(crate) fn cosine_sim(actual: &[f32], expected: &[f64]) -> f64 {
        assert_eq!(actual.len(), expected.len());
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut ne = 0.0_f64;
        for (&a, &e) in actual.iter().zip(expected) {
            let af = f64::from(a);
            dot += af * e;
            na += af * af;
            ne += e * e;
        }
        dot / (na.sqrt() * ne.sqrt()).max(1e-24)
    }

    fn rvec(rng: &mut SplitMix64, n: usize, std: f64) -> Vec<f64> {
        (0..n).map(|_| (rng.next_f64() * 2.0 - 1.0) * std).collect()
    }

    fn rnorm_scaled(rng: &mut SplitMix64, n: usize, mean: f64, spread: f64) -> Vec<f64> {
        (0..n)
            .map(|_| mean + (rng.next_f64() * 2.0 - 1.0) * spread)
            .collect()
    }

    pub(crate) fn linear_w<B: Backend>(
        dev: &B,
        vals: &[f64],
        out_dim: usize,
        in_dim: usize,
        quant_mode: BaseQuantMode,
    ) -> LinearWeight<B> {
        match quant_mode {
            BaseQuantMode::Bf16 => LinearWeight::Bf16(bf16_buf(dev, vals)),
            BaseQuantMode::Q8 { group_size } | BaseQuantMode::Q4 { group_size } => {
                let bits = if matches!(quant_mode, BaseQuantMode::Q4 { .. }) {
                    4
                } else {
                    8
                };
                let mut bytes = Vec::with_capacity(vals.len() * 2);
                for &v in vals {
                    bytes.extend_from_slice(&bf16::from_f32(v as f32).to_le_bytes());
                }
                if in_dim.is_multiple_of(group_size as usize) {
                    LinearWeight::Quant(
                        tensa_core::QuantWeight::from_bf16_bytes(
                            dev, &bytes, out_dim, in_dim, bits, group_size,
                        )
                        .expect("quantize synthetic weight"),
                    )
                } else {
                    LinearWeight::Bf16(bf16_buf(dev, vals))
                }
            }
        }
    }

    pub(crate) fn build_synthetic_model<B: StrandsDeciderBackend>(
        dev: Arc<B>,
    ) -> Arc<StrandsDeciderModel<B>> {
        build_synthetic_model_with_quant(dev, BaseQuantMode::Bf16)
    }

    pub(crate) fn build_synthetic_model_with_quant<B: StrandsDeciderBackend>(
        dev: Arc<B>,
        quant_mode: BaseQuantMode,
    ) -> Arc<StrandsDeciderModel<B>> {
        let mut rng = SplitMix64::new(777);

        let d = 128;
        let inter = 256;
        let ple_dim = 32;
        let n_heads = 4;
        let sl_kvh = 2;
        let fl_kvh = 1;
        let sl_hd = 128;
        let fl_hd = 256;
        let vocab = 64;
        let layer_types = vec![
            LayerAttentionType::SlidingAttention,
            LayerAttentionType::FullAttention,
            LayerAttentionType::SlidingAttention,
            LayerAttentionType::FullAttention,
        ];
        let tc = Gemma4DeciderTextConfig {
            hidden_size: d,
            intermediate_size: inter,
            num_hidden_layers: 4,
            num_attention_heads: n_heads,
            num_key_value_heads: sl_kvh,
            num_global_key_value_heads: Some(fl_kvh),
            head_dim: sl_hd,
            global_head_dim: fl_hd,
            sliding_window: Some(512),
            max_position_embeddings: 131_072,
            attention_k_eq_v: false,
            hidden_size_per_layer_input: ple_dim,
            num_kv_shared_layers: 2,
            use_double_wide_mlp: true,
            enable_moe_block: false,
            tie_word_embeddings: true,
            vocab_size: vocab,
            vocab_size_per_layer_input: vocab,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            bos_token_id: 2,
            pad_token_id: 0,
            eos_token_id: None,
            layer_types,
            rope_parameters: Gemma4RopeParameters {
                sliding_attention: RopeParams {
                    rope_theta: 10_000.0,
                    partial_rotary_factor: 1.0,
                    rope_type: "default".to_owned(),
                },
                full_attention: RopeParams {
                    rope_theta: 1_000_000.0,
                    partial_rotary_factor: 0.25,
                    rope_type: "proportional".to_owned(),
                },
            },
        };
        let config = StrandsDeciderConfig {
            model_type: "gemma4".to_owned(),
            image_token_id: 258_880,
            boi_token_id: 255_999,
            eoi_token_id: 258_882,
            vision_soft_tokens_per_image: 280,
            text: tc.clone(),
            vision: None,
            decision: DecisionConfig {
                interface: "strands-decider".to_owned(),
                format_version: 1,
                prompt: "strands-chat".to_owned(),
                inputs: vec!["text".to_owned()],
                codes: (0..MAX_CODES).map(|i| format!("C{i}")).collect(),
                token_ids: (0..MAX_CODES as u32).collect(),
                temperature: 1.5456,
                final_logit_softcapping: 30.0,
                attention_mode: "prefix_bidir".to_owned(),
                pooling: "last".to_owned(),
                max_length_validated: 4096,
            },
        };

        let embed_tokens = bf16_buf(dev.as_ref(), &rvec(&mut rng, vocab * d, 0.15));
        let ple = Some(PleWeights {
            embed_tokens_per_layer: bf16_buf(
                dev.as_ref(),
                &rvec(&mut rng, vocab * 4 * ple_dim, 0.15),
            ),
            per_layer_model_projection: bf16_buf(
                dev.as_ref(),
                &rvec(&mut rng, 4 * ple_dim * d, 0.08),
            ),
            per_layer_projection_norm: bf16_buf(
                dev.as_ref(),
                &rnorm_scaled(&mut rng, ple_dim, 1.0, 0.1),
            ),
        });

        let scalars = [0.85_f32, 1.15, 0.72, 1.08];
        let mut layers = Vec::new();
        for l in 0..4 {
            let (hd, kvh, k_eq_v) = tc.layer_attn_dims(l);
            let li = tc.layer_intermediate_size(l);
            let q_dim = n_heads * hd;
            let kv_dim = kvh * hd;
            let attn_proj = if tc.is_kv_shared_layer(l) {
                AttnProj::SharedQOnly {
                    q_proj: linear_w(
                        dev.as_ref(),
                        &rvec(&mut rng, q_dim * d, 0.08),
                        q_dim,
                        d,
                        quant_mode,
                    ),
                }
            } else {
                let mut qkv = rvec(&mut rng, q_dim * d, 0.08);
                qkv.extend(rvec(&mut rng, kv_dim * d, 0.08));
                qkv.extend(rvec(&mut rng, kv_dim * d, 0.08));
                AttnProj::FusedQkv {
                    qkv_proj: linear_w(dev.as_ref(), &qkv, q_dim + 2 * kv_dim, d, quant_mode),
                    k_norm: bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, hd, 0.35, 0.05)),
                    k_eq_v,
                }
            };
            let mut gu = rvec(&mut rng, li * d, 0.08);
            gu.extend(rvec(&mut rng, li * d, 0.08));
            layers.push(DeciderLayer {
                attn_type: tc.layer_types[l],
                head_dim: hd,
                kv_heads: kvh,
                inter_dim: li,
                stores_shared_kv: tc.stores_shared_kv(l),
                input_layernorm: bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, d, 1.0, 0.1)),
                attn_proj,
                q_norm: bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, hd, 0.35, 0.05)),
                o_proj: linear_w(
                    dev.as_ref(),
                    &rvec(&mut rng, d * q_dim, 0.08),
                    d,
                    q_dim,
                    quant_mode,
                ),
                post_attention_layernorm: bf16_buf(
                    dev.as_ref(),
                    &rnorm_scaled(&mut rng, d, 1.0, 0.1),
                ),
                pre_feedforward_layernorm: bf16_buf(
                    dev.as_ref(),
                    &rnorm_scaled(&mut rng, d, 1.0, 0.1),
                ),
                gate_up_proj: linear_w(dev.as_ref(), &gu, 2 * li, d, quant_mode),
                down_proj: linear_w(
                    dev.as_ref(),
                    &rvec(&mut rng, d * li, 0.08),
                    d,
                    li,
                    quant_mode,
                ),
                post_feedforward_layernorm: bf16_buf(
                    dev.as_ref(),
                    &rnorm_scaled(&mut rng, d, 1.0, 0.1),
                ),
                ple: Some(LayerPleWeights {
                    input_gate: linear_w(
                        dev.as_ref(),
                        &rvec(&mut rng, ple_dim * d, 0.08),
                        ple_dim,
                        d,
                        quant_mode,
                    ),
                    projection: linear_w(
                        dev.as_ref(),
                        &rvec(&mut rng, d * ple_dim, 0.08),
                        d,
                        ple_dim,
                        quant_mode,
                    ),
                    post_norm: bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, d, 1.0, 0.1)),
                }),
                layer_scalar: scalars[l],
            });
        }
        let final_norm = bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, d, 1.0, 0.1));
        let readout_weight: Vec<bf16> = rvec(&mut rng, MAX_CODES * d, 0.12)
            .into_iter()
            .map(|v| bf16::from_f32(v as f32))
            .collect();

        Arc::new(
            StrandsDeciderModel::from_synthetic_parts(
                dev,
                config,
                dummy_tokenizer(),
                embed_tokens,
                ple,
                layers,
                final_norm,
                readout_weight,
            )
            .expect("build synthetic model"),
        )
    }

    pub(crate) fn load_lora_ab_from_map<B: StrandsDeciderBackend>(
        trainer: &mut LoraTrainer<B>,
        lora_init: &std::collections::HashMap<String, (Vec<f64>, Vec<f64>)>,
    ) {
        let dev = trainer.model.dev.as_ref();
        for p in trainer.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let key = format!("l{}.{}", p.layer, p.target.peft_module_name());
            let (a, b) = &lora_init[&key];
            let a_f32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
            let b_f32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
            p.a_f32 = dev.device_buffer_from_slice(&a_f32).expect("a_f32");
            p.a_bf16 = bf16_buf(dev, a);
            p.b_f32 = dev.device_buffer_from_slice(&b_f32).expect("b_f32");
            p.b_bf16 = bf16_buf(dev, b);
        }
    }

    pub(crate) fn read_all_lora_grads<B: StrandsDeciderBackend>(
        trainer: &LoraTrainer<B>,
    ) -> BTreeMap<String, Vec<f32>> {
        let mut out = BTreeMap::new();
        for p in trainer.layers.iter().flat_map(LayerLora::iter) {
            let key = format!("l{}.{}", p.layer, p.target.peft_module_name());
            let a_bytes = trainer
                .read_bf16_matrix_bytes(&p.a_grad, p.rank, p.in_dim * 2)
                .expect("read dA");
            let a_grad: Vec<f32> = a_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            let b_bytes = trainer
                .read_bf16_matrix_bytes(&p.b_grad, p.out_dim, p.rank * 2)
                .expect("read dB");
            let b_grad: Vec<f32> = b_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            out.insert(format!("{key}.dA"), a_grad);
            out.insert(format!("{key}.dB"), b_grad);
        }
        out
    }
}

#[cfg(all(test, any(target_os = "macos", feature = "cuda")))]
#[allow(clippy::expect_used, clippy::disallowed_methods)]
mod tests {
    use std::sync::Arc;

    use half::bf16;
    use serde::Deserialize;
    use tensa_core::Backend;
    use tensa_ops::ReadoutLossMode;

    use super::{
        test_helpers::{
            bf16_buf, build_synthetic_model, build_synthetic_model_with_quant, cosine_sim,
            dummy_tokenizer, open_test_backend, read_all_lora_grads, rel_l2,
        },
        *,
    };
    use crate::{
        codes::MAX_CODES,
        config::{
            DecisionConfig, Gemma4DeciderTextConfig, Gemma4RopeParameters, LayerAttentionType,
            RopeParams, StrandsDeciderConfig,
        },
        model::{
            AttnProj, BaseQuantMode, DeciderLayer, LayerPleWeights, LinearWeight, PleWeights,
            StrandsDeciderModel,
        },
    };

    #[test]
    fn test_should_match_zero_shot_at_step_zero_reduce_loss_and_roundtrip_peft() {
        let dev = open_test_backend();
        let model = build_synthetic_model(dev);
        let ex = LoraExample {
            state_ids: vec![3, 17, 29, 41, 7],
            question_ids: vec![12, 55, 19, 8],
            num_options: 7,
            target: 3,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };

        // 1. Zero-shot reference from inference engine
        let zs_probs = model
            .forward_token_ids(
                &ex.state_ids,
                &[ex.question_ids.as_slice()],
                &[ex.num_options],
            )
            .expect("zero-shot forward");

        // 2. Step-0 LoRA trainer (B = 0) must match zero-shot probs identically
        let mut trainer = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: 8,
                alpha: 16.0,
                ..LoraConfig::default()
            },
        )
        .expect("init trainer");
        let step0 = trainer.forward_example(&ex).expect("step0 eval");
        for (a, b) in step0.probs.iter().zip(&zs_probs[0]) {
            assert!(
                (a - b).abs() < 1e-3,
                "step-0 LoRA prob mismatch vs zero-shot: {a} vs {b}"
            );
        }

        // 3. 6 gradient steps must monotonically reduce loss
        let mut losses = Vec::new();
        for _ in 0..6 {
            let st = trainer.forward_backward(&ex, 1.0).expect("fwd_bwd");
            assert!(st.loss.is_finite());
            losses.push(st.loss);
            let opt = trainer.optim_step(2e-3).expect("optim_step");
            assert!(opt.grad_norm.is_finite() && opt.grad_norm > 0.0);
        }
        assert!(
            losses[5] < losses[0] * 0.5,
            "expected substantial loss drop over 6 steps, got {losses:?}"
        );

        // 4. PEFT export + reload roundtrip parity + BLAKE3 tamper detection
        let trained_eval = trainer.forward_example(&ex).expect("trained eval");
        let dir = tempfile::tempdir().expect("tempdir");
        trainer
            .export_peft(dir.path(), "deadbeef")
            .expect("export peft");

        let mut trainer2 = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: 8,
                alpha: 16.0,
                ..LoraConfig::default()
            },
        )
        .expect("init trainer2");
        trainer2.load_peft(dir.path()).expect("load peft");
        let reloaded_eval = trainer2.forward_example(&ex).expect("reloaded eval");
        for (a, b) in trained_eval
            .raw_logits
            .iter()
            .zip(&reloaded_eval.raw_logits)
        {
            assert!((a - b).abs() < 1e-4, "PEFT reload mismatch: {a} vs {b}");
        }

        // Tamper safetensors -> BLAKE3 check must reject
        let st_path = dir.path().join("adapter_model.safetensors");
        let mut bytes = std::fs::read(&st_path).expect("read st");
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&st_path, &bytes).expect("write tampered");
        assert!(
            trainer2.load_peft(dir.path()).is_err(),
            "tampered PEFT adapter must fail BLAKE3 verification"
        );
    }

    #[test]
    fn test_should_match_sequential_gradients_with_packed_varlen_microbatch() {
        let dev = open_test_backend();
        let model = build_synthetic_model(dev);
        // 4 variable-length examples with distinct state_len, question_len, and target
        let examples = [
            LoraExample {
                state_ids: vec![3, 17, 29],
                question_ids: vec![12, 55, 19, 8],
                num_options: 7,
                target: 2,
                loss_mode: ReadoutLossMode::CrossEntropy,
            },
            LoraExample {
                state_ids: vec![4, 8, 15, 16, 23],
                question_ids: vec![42, 7, 11, 13, 31, 5],
                num_options: 7,
                target: 5,
                loss_mode: ReadoutLossMode::CrossEntropy,
            },
            LoraExample {
                state_ids: vec![9, 10, 11, 12],
                question_ids: vec![20, 21, 22, 23, 24],
                num_options: 7,
                target: 0,
                loss_mode: ReadoutLossMode::CrossEntropy,
            },
            LoraExample {
                state_ids: vec![1, 2, 3, 4, 5, 6],
                question_ids: vec![30, 31, 32, 33, 34, 35, 36],
                num_options: 7,
                target: 6,
                loss_mode: ReadoutLossMode::CrossEntropy,
            },
        ];
        let ex_refs: Vec<&LoraExample> = examples.iter().collect();
        let weights = [0.25_f32; 4];

        for ckpt_thresh in [1024_usize, 0_usize] {
            let mut trainer = LoraTrainer::new(
                Arc::clone(&model),
                LoraConfig {
                    rank: 8,
                    alpha: 16.0,
                    checkpoint_threshold_seq: ckpt_thresh,
                    ..LoraConfig::default()
                },
            )
            .expect("init trainer");
            // Take 1 step first so LoRA B != 0 (tests BOTH dA, dB, and dx_lora paths!)
            trainer.forward_backward(&examples[0], 1.0).expect("seed");
            trainer.optim_step(1e-2).expect("seed step");

            // 1. Packed forward_batch vs sequential forward_example
            let seq_evals: Vec<LoraEvalOutput> = examples
                .iter()
                .map(|e| trainer.forward_example(e).expect("seq eval"))
                .collect();
            let batch_evals = trainer.forward_batch(&ex_refs).expect("batch eval");
            for (bi, (s, b)) in seq_evals.iter().zip(&batch_evals).enumerate() {
                let s_f64: Vec<f64> = s.raw_logits.iter().map(|&v| f64::from(v)).collect();
                let err = rel_l2(&b.raw_logits, &s_f64);
                let cos = cosine_sim(&b.raw_logits, &s_f64);
                assert!(
                    err < 1e-2 && cos > 0.9999,
                    "[ckpt={ckpt_thresh}] forward_batch[{bi}] logit drift vs seq: \
                     rel_l2={err:.6}, cos={cos:.6}"
                );
            }

            // 2. Sequential B=1 gradient accumulation vs packed B=4 forward_backward_batch
            trainer.zero_grad().expect("zero seq");
            let mut seq_losses = Vec::new();
            for (ex, &w) in examples.iter().zip(&weights) {
                seq_losses.push(trainer.forward_backward(ex, w).expect("seq fb").loss);
            }
            let seq_grads = read_all_lora_grads(&trainer);

            trainer.zero_grad().expect("zero batch");
            let batch_stats = trainer
                .forward_backward_batch(&ex_refs, &weights)
                .expect("batch fb");
            let batch_grads = read_all_lora_grads(&trainer);

            for (bi, (&sl, bs)) in seq_losses.iter().zip(&batch_stats).enumerate() {
                assert!(
                    (sl - bs.loss).abs() < 5e-3,
                    "[ckpt={ckpt_thresh}] loss[{bi}] mismatch: seq={sl:.6}, batch={:.6}",
                    bs.loss
                );
            }
            assert_eq!(seq_grads.len(), 48);
            let mut max_err = 0.0_f64;
            let mut min_cos = 1.0_f64;
            let mut worst_k = String::new();
            for (k, sg) in &seq_grads {
                let sg_f64: Vec<f64> = sg.iter().map(|&v| f64::from(v)).collect();
                let bg = &batch_grads[k];
                let err = rel_l2(bg, &sg_f64);
                let cos = cosine_sim(bg, &sg_f64);
                if err > max_err {
                    max_err = err;
                    worst_k = k.clone();
                }
                if cos < min_cos {
                    min_cos = cos;
                }
                assert!(
                    err < 1.5e-2 && cos > 0.9998,
                    "[ckpt={ckpt_thresh}] packed B=4 grad mismatch on {k}: rel_l2={err:.6}, \
                     cos={cos:.6}"
                );
            }

            // 3. Packed B=4 forward_backward_custom_batch vs 4x sequential forward_backward_custom
            let custom_grad = |raw: &[f32], bi: usize| -> Vec<f32> {
                raw.iter()
                    .enumerate()
                    .map(|(j, &v)| 0.05 * (v - (bi as f32 * 0.1 + j as f32 * 0.03)))
                    .collect()
            };
            trainer.zero_grad().expect("zero custom seq");
            for (bi, ex) in examples.iter().enumerate() {
                trainer
                    .forward_backward_custom(ex, |raw| Ok(((), custom_grad(raw, bi))))
                    .expect("custom seq");
            }
            let custom_seq_grads = read_all_lora_grads(&trainer);

            trainer.zero_grad().expect("zero custom batch");
            trainer
                .forward_backward_custom_batch(&ex_refs, |bi, raw| Ok(((), custom_grad(raw, bi))))
                .expect("custom batch");
            let custom_batch_grads = read_all_lora_grads(&trainer);
            let mut max_custom_err = 0.0_f64;
            for (k, sg) in &custom_seq_grads {
                let sg_f64: Vec<f64> = sg.iter().map(|&v| f64::from(v)).collect();
                let err = rel_l2(&custom_batch_grads[k], &sg_f64);
                let cos = cosine_sim(&custom_batch_grads[k], &sg_f64);
                max_custom_err = max_custom_err.max(err);
                assert!(
                    err < 1.5e-2 && cos > 0.9998,
                    "[ckpt={ckpt_thresh}] custom packed B=4 grad mismatch on {k}: \
                     rel_l2={err:.6}, cos={cos:.6}"
                );
            }
            eprintln!(
                "[ckpt={ckpt_thresh}] Packed varlen B=4 vs 4x seq PASS (48/48): \
                 ce_worst={worst_k} (rel_l2={max_err:.6}, min_cos={min_cos:.6}), \
                 custom_worst={max_custom_err:.6}"
            );
        }
    }

    #[test]
    fn test_should_converge_and_preserve_packed_parity_with_fused_qlora_q4_and_q8() {
        let dev = open_test_backend();
        let bf16_model = build_synthetic_model(Arc::clone(&dev));
        let bf16_lin_bytes = bf16_model.linear_memory_bytes();

        let examples = [
            LoraExample {
                state_ids: vec![3, 17, 29],
                question_ids: vec![12, 55, 19, 8],
                num_options: 7,
                target: 2,
                loss_mode: ReadoutLossMode::CrossEntropy,
            },
            LoraExample {
                state_ids: vec![4, 8, 15, 16, 23],
                question_ids: vec![42, 7, 11, 13, 31, 5],
                num_options: 7,
                target: 5,
                loss_mode: ReadoutLossMode::CrossEntropy,
            },
            LoraExample {
                state_ids: vec![9, 10, 11, 12],
                question_ids: vec![20, 21, 22, 23, 24],
                num_options: 7,
                target: 0,
                loss_mode: ReadoutLossMode::CrossEntropy,
            },
            LoraExample {
                state_ids: vec![1, 2, 3, 4, 5, 6],
                question_ids: vec![30, 31, 32, 33, 34, 35, 36],
                num_options: 7,
                target: 6,
                loss_mode: ReadoutLossMode::CrossEntropy,
            },
        ];
        let ex_refs: Vec<&LoraExample> = examples.iter().collect();
        let weights = [0.25_f32; 4];

        for (qmode, min_compression) in [
            (BaseQuantMode::Q8 { group_size: 32 }, 1.7_f64),
            (BaseQuantMode::Q4 { group_size: 32 }, 2.9_f64),
        ] {
            let qmodel = build_synthetic_model_with_quant(Arc::clone(&dev), qmode);
            let compression = (bf16_lin_bytes as f64) / (qmodel.linear_memory_bytes() as f64);
            assert!(
                compression >= min_compression,
                "{qmode:?} linear compression {compression:.2}x < {min_compression}x"
            );

            let mut trainer = LoraTrainer::new(
                Arc::clone(&qmodel),
                LoraConfig {
                    rank: 8,
                    alpha: 16.0,
                    ..LoraConfig::default()
                },
            )
            .expect("init QLoRA trainer");

            // 1. Step-0 QLoRA matches quantized zero-shot inference identically
            let zs_probs = qmodel
                .forward_token_ids(
                    &examples[0].state_ids,
                    &[examples[0].question_ids.as_slice()],
                    &[examples[0].num_options],
                )
                .expect("quant zs");
            let step0 = trainer.forward_example(&examples[0]).expect("step0");
            for (a, b) in step0.probs.iter().zip(&zs_probs[0]) {
                assert!(
                    (a - b).abs() < 1e-3,
                    "{qmode:?} step-0 drift vs quant zero-shot: {a} vs {b}"
                );
            }

            // 2. 6 QLoRA steps must sharply reduce loss
            let mut losses = Vec::new();
            for _ in 0..6 {
                let st = trainer
                    .forward_backward(&examples[0], 1.0)
                    .expect("qlora fb");
                assert!(st.loss.is_finite());
                losses.push(st.loss);
                let opt = trainer.optim_step(2e-3).expect("qlora optim");
                assert!(opt.grad_norm.is_finite() && opt.grad_norm > 0.0);
            }
            assert!(
                losses[5] < losses[0] * 0.5,
                "{qmode:?} expected sharp loss drop, got {losses:?}"
            );

            // 3. Packed B=4 varlen gradients must match 4x sequential B=1 on quantized base!
            trainer.zero_grad().expect("zero seq");
            for (ex, &w) in examples.iter().zip(&weights) {
                trainer.forward_backward(ex, w).expect("seq fb");
            }
            let seq_grads = read_all_lora_grads(&trainer);

            trainer.zero_grad().expect("zero batch");
            trainer
                .forward_backward_batch(&ex_refs, &weights)
                .expect("batch fb");
            let batch_grads = read_all_lora_grads(&trainer);

            let mut worst_err = 0.0_f64;
            let mut min_cos = 1.0_f64;
            for (k, sg) in &seq_grads {
                let sg_f64: Vec<f64> = sg.iter().map(|&v| f64::from(v)).collect();
                let err = rel_l2(&batch_grads[k], &sg_f64);
                let cos = cosine_sim(&batch_grads[k], &sg_f64);
                worst_err = worst_err.max(err);
                min_cos = min_cos.min(cos);
                assert!(
                    err < 3e-2 && cos > 0.999,
                    "{qmode:?} packed B=4 grad mismatch on {k}: rel_l2={err:.6}, cos={cos:.6}"
                );
            }
            eprintln!(
                "[QLoRA {qmode:?} PASS] linear_compression={compression:.2}x | loss {:.3}->{:.3} \
                 | B=4 worst_rel_l2={worst_err:.6}, min_cos={min_cos:.6}",
                losses[0], losses[5]
            );
        }
    }

    #[derive(Deserialize)]
    struct GoldenMeta {
        vocab: usize,
        hidden_size: usize,
        intermediate_size: usize,
        ple_dim: usize,
        n_heads: usize,
        sl_kv_h: usize,
        fl_kv_h: usize,
        sl_hd: usize,
        fl_hd: usize,
        rank: usize,
        alpha: f32,
        eps: f32,
        softcap: f32,
        temperature: f32,
        emd_weight: f32,
        num_options: usize,
        target: usize,
        state_ids: Vec<u32>,
        question_ids: Vec<u32>,
        layer_scalars: Vec<f32>,
    }

    #[derive(Deserialize)]
    struct GoldenLayer {
        input_layernorm: Vec<f64>,
        q_norm: Vec<f64>,
        q_proj: Vec<f64>,
        k_proj: Option<Vec<f64>>,
        v_proj: Option<Vec<f64>>,
        k_norm: Option<Vec<f64>>,
        o_proj: Vec<f64>,
        post_attention_layernorm: Vec<f64>,
        pre_feedforward_layernorm: Vec<f64>,
        gate_proj: Vec<f64>,
        up_proj: Vec<f64>,
        down_proj: Vec<f64>,
        post_feedforward_layernorm: Vec<f64>,
        ple_input_gate: Vec<f64>,
        ple_projection: Vec<f64>,
        ple_post_norm: Vec<f64>,
        layer_scalar: f32,
    }

    #[derive(Deserialize)]
    struct GoldenWeights {
        embed_tokens: Vec<f64>,
        embed_tokens_per_layer: Vec<f64>,
        per_layer_model_projection: Vec<f64>,
        per_layer_projection_norm: Vec<f64>,
        final_norm: Vec<f64>,
        readout_weight: Vec<f64>,
        layers: Vec<GoldenLayer>,
    }

    #[derive(Deserialize)]
    struct GoldenLoraAb {
        #[serde(rename = "A")]
        a: Vec<f64>,
        #[serde(rename = "B")]
        b: Vec<f64>,
    }

    #[derive(Deserialize)]
    struct GoldenCase {
        raw_logits: Vec<f64>,
        loss: f64,
        grads: std::collections::HashMap<String, Vec<f64>>,
    }

    #[derive(Deserialize)]
    struct GoldenFixture {
        meta: GoldenMeta,
        weights: GoldenWeights,
        lora_init: std::collections::HashMap<String, GoldenLoraAb>,
        ce: GoldenCase,
        score_emd: GoldenCase,
        ce_bf16: GoldenCase,
        score_emd_bf16: GoldenCase,
    }

    #[test]
    fn test_should_match_pytorch_fp64_autograd_on_4layer_gemma4_with_kv_sharing_and_ple() {
        let Ok(path) = std::env::var("TENSA_PYTORCH_LORA_GOLDEN_JSON") else {
            return;
        };
        let raw = std::fs::read_to_string(&path).expect("read golden json");
        let fx: GoldenFixture = serde_json::from_str(&raw).expect("parse golden json");
        let m = &fx.meta;
        assert_eq!(m.layer_scalars.len(), 4);

        let dev = open_test_backend();
        let layer_types = vec![
            LayerAttentionType::SlidingAttention,
            LayerAttentionType::FullAttention,
            LayerAttentionType::SlidingAttention,
            LayerAttentionType::FullAttention,
        ];
        let tc = Gemma4DeciderTextConfig {
            hidden_size: m.hidden_size,
            intermediate_size: m.intermediate_size,
            num_hidden_layers: 4,
            num_attention_heads: m.n_heads,
            num_key_value_heads: m.sl_kv_h,
            num_global_key_value_heads: Some(m.fl_kv_h),
            head_dim: m.sl_hd,
            global_head_dim: m.fl_hd,
            sliding_window: Some(512),
            max_position_embeddings: 131_072,
            attention_k_eq_v: false,
            hidden_size_per_layer_input: m.ple_dim,
            num_kv_shared_layers: 2,
            use_double_wide_mlp: true,
            enable_moe_block: false,
            tie_word_embeddings: true,
            vocab_size: m.vocab,
            vocab_size_per_layer_input: m.vocab,
            rms_norm_eps: m.eps,
            final_logit_softcapping: m.softcap,
            bos_token_id: 2,
            pad_token_id: 0,
            eos_token_id: None,
            layer_types,
            rope_parameters: Gemma4RopeParameters {
                sliding_attention: RopeParams {
                    rope_theta: 10_000.0,
                    partial_rotary_factor: 1.0,
                    rope_type: "default".to_owned(),
                },
                full_attention: RopeParams {
                    rope_theta: 1_000_000.0,
                    partial_rotary_factor: 0.25,
                    rope_type: "proportional".to_owned(),
                },
            },
        };
        let config = StrandsDeciderConfig {
            model_type: "gemma4".to_owned(),
            image_token_id: 258_880,
            boi_token_id: 255_999,
            eoi_token_id: 258_882,
            vision_soft_tokens_per_image: 280,
            text: tc.clone(),
            vision: None,
            decision: DecisionConfig {
                interface: "strands-decider".to_owned(),
                format_version: 1,
                prompt: "strands-chat".to_owned(),
                inputs: vec!["text".to_owned()],
                codes: (0..MAX_CODES).map(|i| format!("C{i}")).collect(),
                token_ids: (0..MAX_CODES as u32).collect(),
                temperature: m.temperature,
                final_logit_softcapping: m.softcap,
                attention_mode: "prefix_bidir".to_owned(),
                pooling: "last".to_owned(),
                max_length_validated: 4096,
            },
        };

        let w = &fx.weights;
        let ple = Some(PleWeights {
            embed_tokens_per_layer: bf16_buf(dev.as_ref(), &w.embed_tokens_per_layer),
            per_layer_model_projection: bf16_buf(dev.as_ref(), &w.per_layer_model_projection),
            per_layer_projection_norm: bf16_buf(dev.as_ref(), &w.per_layer_projection_norm),
        });
        let mut layers = Vec::new();
        for (l, gl) in w.layers.iter().enumerate() {
            let (hd, kvh, k_eq_v) = tc.layer_attn_dims(l);
            let li = tc.layer_intermediate_size(l);
            let attn_proj = if tc.is_kv_shared_layer(l) {
                AttnProj::SharedQOnly {
                    q_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.q_proj)),
                }
            } else {
                let mut qkv = gl.q_proj.clone();
                qkv.extend(gl.k_proj.as_ref().expect("k_proj"));
                qkv.extend(gl.v_proj.as_ref().expect("v_proj"));
                AttnProj::FusedQkv {
                    qkv_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &qkv)),
                    k_norm: bf16_buf(dev.as_ref(), gl.k_norm.as_ref().expect("k_norm")),
                    k_eq_v,
                }
            };
            let mut gu = gl.gate_proj.clone();
            gu.extend(&gl.up_proj);
            layers.push(DeciderLayer {
                attn_type: tc.layer_types[l],
                head_dim: hd,
                kv_heads: kvh,
                inter_dim: li,
                stores_shared_kv: tc.stores_shared_kv(l),
                input_layernorm: bf16_buf(dev.as_ref(), &gl.input_layernorm),
                attn_proj,
                q_norm: bf16_buf(dev.as_ref(), &gl.q_norm),
                o_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.o_proj)),
                post_attention_layernorm: bf16_buf(dev.as_ref(), &gl.post_attention_layernorm),
                pre_feedforward_layernorm: bf16_buf(dev.as_ref(), &gl.pre_feedforward_layernorm),
                gate_up_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gu)),
                down_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.down_proj)),
                post_feedforward_layernorm: bf16_buf(dev.as_ref(), &gl.post_feedforward_layernorm),
                ple: Some(LayerPleWeights {
                    input_gate: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.ple_input_gate)),
                    projection: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.ple_projection)),
                    post_norm: bf16_buf(dev.as_ref(), &gl.ple_post_norm),
                }),
                layer_scalar: gl.layer_scalar,
            });
        }
        let readout_weight: Vec<bf16> = w
            .readout_weight
            .iter()
            .map(|&v| bf16::from_f32(v as f32))
            .collect();
        let model = Arc::new(
            StrandsDeciderModel::from_synthetic_parts(
                Arc::clone(&dev),
                config,
                dummy_tokenizer(),
                bf16_buf(dev.as_ref(), &w.embed_tokens),
                ple,
                layers,
                bf16_buf(dev.as_ref(), &w.final_norm),
                readout_weight,
            )
            .expect("build golden model"),
        );

        for ckpt_thresh in [1024_usize, 0_usize] {
            let mut trainer = LoraTrainer::new(
                Arc::clone(&model),
                LoraConfig {
                    rank: m.rank,
                    alpha: m.alpha,
                    emd_weight: m.emd_weight,
                    checkpoint_threshold_seq: ckpt_thresh,
                    ..LoraConfig::default()
                },
            )
            .expect("init golden trainer");

            // Load exact non-zero LoRA A & B from PyTorch golden fixture
            for p in trainer.layers.iter_mut().flat_map(LayerLora::iter_mut) {
                let key = format!("l{}.{}", p.layer, p.target.peft_module_name());
                let ab = &fx.lora_init[&key];
                let a_f32: Vec<f32> = ab.a.iter().map(|&v| v as f32).collect();
                let b_f32: Vec<f32> = ab.b.iter().map(|&v| v as f32).collect();
                p.a_f32 = dev.device_buffer_from_slice(&a_f32).expect("a_f32");
                p.a_bf16 = bf16_buf(dev.as_ref(), &ab.a);
                p.b_f32 = dev.device_buffer_from_slice(&b_f32).expect("b_f32");
                p.b_bf16 = bf16_buf(dev.as_ref(), &ab.b);
            }

            for (label, loss_mode, case_fp64, case_bf16) in [
                ("CE", ReadoutLossMode::CrossEntropy, &fx.ce, &fx.ce_bf16),
                (
                    "ScoreEmd",
                    ReadoutLossMode::ScoreEmd,
                    &fx.score_emd,
                    &fx.score_emd_bf16,
                ),
            ] {
                trainer.zero_grad().expect("zero_grad");
                let ex = LoraExample {
                    state_ids: m.state_ids.clone(),
                    question_ids: m.question_ids.clone(),
                    num_options: m.num_options,
                    target: m.target,
                    loss_mode,
                };
                let ev = trainer.forward_example(&ex).expect("fwd");
                let logit_err_bf16 = rel_l2(&ev.raw_logits, &case_bf16.raw_logits);
                let logit_err_fp64 = rel_l2(&ev.raw_logits, &case_fp64.raw_logits);
                let st = trainer.forward_backward(&ex, 1.0).expect("fwd_bwd");
                let loss_err_bf16 =
                    (f64::from(st.loss) - case_bf16.loss).abs() / case_bf16.loss.abs().max(1e-6);

                let mut max_bf16_err = 0.0_f64;
                let mut min_fp64_cos = 1.0_f64;
                let mut worst_bf16_name = String::new();
                let mut worst_cos_name = String::new();
                let all_grads = read_all_lora_grads(&trainer);
                let checked = all_grads.len();
                for (gkey, grad) in &all_grads {
                    let err_bf16 = rel_l2(grad, &case_bf16.grads[gkey]);
                    let cos_bf16 = cosine_sim(grad, &case_bf16.grads[gkey]);
                    let cos_fp64 = cosine_sim(grad, &case_fp64.grads[gkey]);
                    if err_bf16 > max_bf16_err {
                        max_bf16_err = err_bf16;
                        worst_bf16_name = gkey.clone();
                    }
                    if cos_fp64 < min_fp64_cos {
                        min_fp64_cos = cos_fp64;
                        worst_cos_name = gkey.clone();
                    }
                    assert!(
                        err_bf16 < 6e-2 && cos_bf16 > 0.998,
                        "[{label} ckpt={ckpt_thresh}] {gkey} vs PyTorch BF16 \
                         rel_l2={err_bf16:.6}, cos={cos_bf16:.6}"
                    );
                    assert!(
                        cos_fp64 > 0.98,
                        "[{label} ckpt={ckpt_thresh}] {gkey} vs PyTorch FP64 cosine={cos_fp64:.6} \
                         < 0.98"
                    );
                }
                assert_eq!(checked, 48, "expected all 48 LoRA gradient tensors checked");
                assert!(
                    logit_err_bf16 < 1.5e-2 && loss_err_bf16 < 1e-2,
                    "[{label} ckpt={ckpt_thresh}] logits_bf16={logit_err_bf16:.6}, \
                     loss_bf16={loss_err_bf16:.6}"
                );
                eprintln!(
                    "[{label} ckpt={ckpt_thresh}] PyTorch 4-layer golden PASS ({checked}/48): \
                     logits_bf16={logit_err_bf16:.6} (fp64={logit_err_fp64:.6}), \
                     loss_bf16={loss_err_bf16:.6}, worst_grad_bf16={worst_bf16_name} \
                     ({max_bf16_err:.6}), min_fp64_cos={worst_cos_name} ({min_fp64_cos:.6})"
                );
            }
        }
    }

    #[test]
    fn test_should_merge_lora_into_bf16_base_with_zero_inference_divergence_and_support_lora_plus()
    {
        let dev = open_test_backend();
        let model = build_synthetic_model(Arc::clone(&dev));
        let cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: LoraTarget::all(),
            layer_range: None,
            seed: 99,
            weight_decay: 0.01,
            lora_plus_b_lr_ratio: 4.0,
            ..LoraConfig::default()
        };
        let mut trainer = LoraTrainer::new(Arc::clone(&model), cfg).expect("init trainer");

        let ex = LoraExample {
            state_ids: vec![11, 22, 33, 44, 55, 66],
            question_ids: vec![77, 88, 99, 101],
            num_options: 5,
            target: 3,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };
        let loss0 = trainer.forward_example(&ex).expect("fwd0").nll;
        for _ in 0..5 {
            trainer.forward_backward(&ex, 1.0).expect("fwd_bwd");
            trainer.optim_step(4e-3).expect("optim_step");
        }
        let adapted = trainer.forward_example(&ex).expect("adapted");
        assert!(
            adapted.nll < loss0 * 0.5,
            "LoRA+ failed to converge: {loss0:.4} -> {:.4}",
            adapted.nll
        );

        // Merge trained adapters in-place into base BF16 weights on GPU
        let merged_count = trainer
            .merge_into_base_bf16()
            .expect("merge_into_base_bf16");
        assert_eq!(merged_count, 24, "expected all 24 LoRA adapters merged");

        // Plain zero-overhead base model inference must match LoRA-active forward probabilities!
        let merged_probs = model
            .forward_token_ids(
                &ex.state_ids,
                &[ex.question_ids.as_slice()],
                &[ex.num_options],
            )
            .expect("merged base inference");
        let max_diff = adapted
            .probs
            .iter()
            .zip(&merged_probs[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 5e-3,
            "merged base inference diverged from LoRA forward: max_prob_diff={max_diff:.6}"
        );
        eprintln!(
            "[LoRA+ & Merge PASS] nll {loss0:.4}->{:.4} | merged={merged_count} adapters | \
             zero-overhead merged vs LoRA max_prob_diff={max_diff:.6}",
            adapted.nll
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_should_export_peft_and_apply_offline_with_8bit_adamw() {
        let dev = open_test_backend();
        let model_fp32 = build_synthetic_model(Arc::clone(&dev));
        let model_q8 = build_synthetic_model(Arc::clone(&dev));

        let base_cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: LoraTarget::all(),
            layer_range: None,
            seed: 123,
            weight_decay: 0.01,
            lora_plus_b_lr_ratio: 4.0,
            optimizer_8bit: false,
            ..LoraConfig::default()
        };
        let q8_cfg = LoraConfig {
            optimizer_8bit: true,
            ..base_cfg.clone()
        };
        let tr_fp32 = LoraTrainer::new(Arc::clone(&model_fp32), base_cfg).expect("fp32 trainer");
        let mut tr_q8 = LoraTrainer::new(Arc::clone(&model_q8), q8_cfg).expect("q8 trainer");
        assert!(
            tr_q8.trainer_memory_bytes() < tr_fp32.trainer_memory_bytes(),
            "8-bit AdamW must reduce trainer memory: q8={} >= fp32={}",
            tr_q8.trainer_memory_bytes(),
            tr_fp32.trainer_memory_bytes()
        );

        let ex = LoraExample {
            state_ids: vec![7, 13, 19, 23, 29, 31],
            question_ids: vec![37, 41, 43, 47],
            num_options: 5,
            target: 2,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };
        let nll0 = tr_q8.forward_example(&ex).expect("fwd0").nll;
        for _ in 0..6 {
            tr_q8.forward_backward(&ex, 1.0).expect("fwd_bwd");
            tr_q8.optim_step(4e-3).expect("optim_step");
        }
        let adapted = tr_q8.forward_example(&ex).expect("adapted");
        assert!(
            adapted.nll < nll0 * 0.4,
            "8-bit AdamW LoRA+ failed to converge: {nll0:.4} -> {:.4}",
            adapted.nll
        );

        // Export to standard HF PEFT directory, then load into a fresh base model & merge offline!
        let dir =
            std::env::temp_dir().join(format!("tensa_peft_offline_merge_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        tr_q8.export_peft(&dir, "test-sha").expect("export_peft");

        let fresh = build_synthetic_model(Arc::clone(&dev));
        let merged = fresh.apply_peft_adapter(&dir).expect("apply_peft_adapter");
        assert_eq!(merged, 24);
        let _ = std::fs::remove_dir_all(&dir);

        let probs_merged = fresh
            .forward_token_ids(
                &ex.state_ids,
                &[ex.question_ids.as_slice()],
                &[ex.num_options],
            )
            .expect("merged fwd");
        let max_diff = adapted
            .probs
            .iter()
            .zip(&probs_merged[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 5e-3,
            "offline PEFT merge diverged: max_prob_diff={max_diff:.6}"
        );
        eprintln!(
            "[8-bit AdamW + Offline PEFT Merge PASS] nll {nll0:.4}->{:.4} | merged={merged} | \
             max_prob_diff={max_diff:.6}",
            adapted.nll
        );
    }
}
