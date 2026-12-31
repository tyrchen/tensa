//! LoRA configuration, target definitions, training examples, step statistics, and sequence
//! packing.

use serde::{Deserialize, Serialize};
use tensa_ops::ReadoutLossMode;

use crate::{
    codes::MAX_CODES,
    error::{Result, StrandsDeciderError},
    kernels::StrandsDeciderBackend,
    model::StrandsDeciderModel,
    prompt::render_request,
    request::{DecideRequest, QuestionKind},
};

pub(super) const GRAD_NORM_BLOCKS_PER_TENSOR: usize = 8;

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

    pub(super) fn validate(&self, num_layers: usize) -> Result<()> {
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

/// One sequence's slice inside a packed varlen micro-batch (`M_total = sum(seq_len)`).
#[derive(Debug, Clone, Copy)]
pub(super) struct PackedSeq {
    pub(super) row_offset: usize,
    pub(super) seq_len: usize,
    pub(super) state_len: usize,
}

pub(super) fn validate_example(ex: &LoraExample) -> Result<()> {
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
pub(super) fn pack_examples(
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
