//! Unified library-level end-to-end SFT training job runner (`job.rs`) shared by both the CLI
//! (`tensa train auto` / `tensa train sft`) and `tensa serve` / Tensa Studio (`POST
//! /v1/train/jobs`).
//!
//! Eliminates boilerplate and turns raw examples into a verified, evaluated PEFT adapter:
//! 1. **Auto-Config** (`derive_auto_sft_config`): picks single-GPU-optimal defaults (quantization,
//!    LoRA rank, LoRA+ multiplier, 8-bit AdamW, learning rate, epochs, token packing budget, and
//!    validation split) from dataset size and available GPU memory.
//! 2. **Automatic Held-Out Validation, Best Snapshot & Early Stopping**: splits 90/10 when no
//!    explicit eval split is given, tracks `val_nll` after every epoch, snapshots the best LoRA
//!    weights in host RAM (`0` extra GPU VRAM), and stops early if validation stops improving.
//! 3. **Before vs After Evaluation Report**: greedily samples up to `N` held-out validation prompts
//!    with `apply_lora = false` (base) before training and `apply_lora = true` (best adapted
//!    weights) after training, writing `eval_report.json` alongside the exported PEFT adapter so
//!    users immediately see whether their model actually improved.
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use serde::{Deserialize, Serialize};
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};

use crate::{
    checkpoint::run_with_oom_backoff,
    checkpointing::CheckpointingMode,
    data::{CausalExample, pack_indices_by_token_budget},
    error::{LmTrainError, Result},
    lora::{CausalLoraConfig, CausalLoraTrainer, LoraTarget, SplitMix64},
    model::{BaseQuantMode, CausalLmModel},
    sampler::{CausalSampler, SamplingParams},
    step_graph::bucket_token_len,
    telemetry::{
        HardwareComputeEnvelope, MetricRecord, MetricsWriter, ModelCardSpec,
        estimate_step_compute_telemetry, write_model_card,
    },
    tok_cache::SftDataset,
};

const GIB: usize = 1024 * 1024 * 1024;

/// Single-GPU auto-derived training hyperparameters produced by [`derive_auto_sft_config`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoSftPlan {
    /// Recommended base model preset when the user did not specify `--model`.
    pub recommended_model: String,
    /// Recommended quantization mode (`bf16` / `q8` / `q4`).
    pub quant: BaseQuantMode,
    /// LoRA rank `r`.
    pub rank: usize,
    /// LoRA scaling `alpha`.
    pub alpha: f32,
    /// LoRA+ B-matrix LR multiplier.
    pub lora_plus: f32,
    /// Use 8-bit block-quantized AdamW.
    pub optim_8bit: bool,
    /// Peak learning rate.
    pub lr: f32,
    /// Number of training epochs.
    pub epochs: usize,
    /// Effective mini-batch size.
    pub batch_size: usize,
    /// Maximum sequences per packed micro-batch.
    pub micro_batch: usize,
    /// Token-budget packing cap (`0` disables token packing).
    pub pack_tokens: usize,
    /// Maximum sequence length in tokens.
    pub max_seq_len: usize,
    /// Held-out validation split ratio (`0.0..0.5`).
    pub val_ratio: f32,
    /// Stop early after this many consecutive non-improving validation evaluations (`0` disables).
    pub early_stop_patience: usize,
    /// Optional intra-epoch validation interval in optimizer steps (`0` = end-of-epoch only; auto
    /// defaults to `200` on large datasets with `>= 400` steps/epoch).
    #[serde(default)]
    pub eval_every_steps: usize,
    /// Human-readable explanation of why these settings were chosen.
    pub rationale: String,
}

/// Derives sensible single-GPU SFT defaults from dataset size, available VRAM budget (in bytes,
/// `0` when unknown), and model hidden size (`0` when model is not yet loaded).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn derive_auto_sft_config(
    num_examples: usize,
    vram_budget_bytes: usize,
    hidden_size: usize,
) -> AutoSftPlan {
    let budget = if vram_budget_bytes == 0 {
        16 * GIB
    } else {
        vram_budget_bytes
    };
    let recommended_model = if budget >= 12 * GIB {
        "qwen3-1.7b".to_owned()
    } else {
        "qwen3-0.6b".to_owned()
    };

    // Tiny models (< 1B, hidden_size <= 1024) on >= 16 GiB fit easily in full BF16; larger models
    // default to zero-materialization Q4 QLoRA + 8-bit AdamW.
    let quant = if hidden_size > 0 && hidden_size <= 1024 && budget >= 16 * GIB {
        BaseQuantMode::Bf16
    } else {
        BaseQuantMode::Q4 { group_size: 64 }
    };

    let (rank, epochs, lr) = if num_examples <= 60 {
        (8, 5, 3.0e-4_f32)
    } else if num_examples <= 500 {
        (16, 3, 3.0e-4_f32)
    } else {
        (32, 2, 2.0e-4_f32)
    };
    let alpha = (rank * 2) as f32;
    let pack_tokens = if budget >= 20 * GIB { 2048 } else { 1024 };
    let batch_size = if num_examples < 16 { 2 } else { 4 };
    let micro_batch = batch_size.min(4);
    let val_ratio = if num_examples >= 5 { 0.1 } else { 0.0 };
    let early_stop_patience = 2;
    let steps_per_epoch = num_examples.div_ceil(batch_size.max(1));
    let eval_every_steps = if steps_per_epoch >= 400 { 200 } else { 0 };

    let rationale = format!(
        "auto-tuned for {num_examples} examples on {:.1} GiB single-GPU budget: quant={quant:?}, \
         r={rank}, epochs={epochs}, lr={lr:.1e}, pack_tokens={pack_tokens}, val_split={:.0}%{}",
        budget as f64 / GIB as f64,
        val_ratio * 100.0,
        if eval_every_steps > 0 {
            format!(", eval_every={eval_every_steps} steps")
        } else {
            String::new()
        }
    );

    AutoSftPlan {
        recommended_model,
        quant,
        rank,
        alpha,
        lora_plus: 4.0,
        optim_8bit: true,
        lr,
        epochs,
        batch_size,
        micro_batch,
        pack_tokens,
        max_seq_len: 512,
        val_ratio,
        early_stop_patience,
        eval_every_steps,
        rationale,
    }
}

fn default_targets_spec() -> String {
    "all".to_owned()
}

const fn default_cuda_graph_true() -> bool {
    true
}

/// Complete configuration for [`run_sft_job`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SftJobConfig {
    /// Output directory for exported PEFT adapter + `eval_report.json`.
    pub out_dir: PathBuf,
    /// LoRA rank `r`.
    pub rank: usize,
    /// LoRA scaling `alpha`.
    pub alpha: f32,
    /// LoRA+ B-matrix multiplier (`1.0` = standard LoRA, `4.0` = LoRA+).
    pub lora_plus: f32,
    /// Use 8-bit block-quantized AdamW.
    pub optim_8bit: bool,
    /// Peak AdamW learning rate.
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    pub weight_decay: f32,
    /// Number of training epochs.
    pub epochs: usize,
    /// Effective mini-batch size.
    pub batch_size: usize,
    /// Maximum sequences per packed GPU micro-batch.
    pub micro_batch: usize,
    /// Optional token-budget packing cap (`0` disables token-budget packing).
    pub pack_tokens: usize,
    /// Held-out validation fraction when `eval_examples` is empty (`0.0` disables auto-split).
    pub val_ratio: f32,
    /// Consecutive non-improving validation epochs before early stopping (`0` disables).
    pub early_stop_patience: usize,
    /// Number of held-out prompts to compare Before vs After (`0` disables generation compare).
    pub compare_samples: usize,
    /// Maximum new tokens generated per Before/After comparison sample.
    pub compare_max_new_tokens: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Optional existing PEFT adapter directory to warm-start LoRA weights from (multi-stage
    /// training continuation without offline weight merge).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_adapter: Option<PathBuf>,
    /// Optional directory to save atomic BLAKE3-verified full-state checkpoints after every epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<PathBuf>,
    /// Optional existing `save_state` checkpoint directory to resume weights, optimizer state,
    /// and step counter from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume: Option<PathBuf>,
    /// LoRA target modules specification (`"all"`, `"attn"`, `"mlp"`, or comma-separated names).
    #[serde(default = "default_targets_spec")]
    pub targets: String,
    /// Optional NEFTune uniform embedding noise magnitude (`0.0` disables; e.g. `5.0`).
    #[serde(default)]
    pub neftune_alpha: f32,
    /// Optional intra-epoch validation interval in optimizer steps (`0` = end-of-epoch only).
    #[serde(default)]
    pub eval_every_steps: usize,
    /// Optional intra-epoch atomic checkpoint interval in optimizer steps (`0` = end-of-epoch
    /// only).
    #[serde(default)]
    pub save_every_steps: usize,
    /// Activation checkpointing policy (`Auto`, `Off`, `Selective`, `EveryK(k)`, `Full`).
    #[serde(default)]
    pub checkpointing: CheckpointingMode,
    /// Enable whole-step CUDA Graph capture/replay on static-bucket CUDA runs (default `true`).
    #[serde(default = "default_cuda_graph_true")]
    pub cuda_graph: bool,
}

impl SftJobConfig {
    /// Builds an [`SftJobConfig`] directly from an [`AutoSftPlan`] and output directory.
    #[must_use]
    pub fn from_auto_plan(plan: &AutoSftPlan, out_dir: PathBuf) -> Self {
        Self {
            out_dir,
            rank: plan.rank,
            alpha: plan.alpha,
            lora_plus: plan.lora_plus,
            optim_8bit: plan.optim_8bit,
            lr: plan.lr,
            weight_decay: 1e-2,
            epochs: plan.epochs,
            batch_size: plan.batch_size,
            micro_batch: plan.micro_batch,
            pack_tokens: plan.pack_tokens,
            val_ratio: plan.val_ratio,
            early_stop_patience: plan.early_stop_patience,
            compare_samples: 3,
            compare_max_new_tokens: 48,
            seed: 42,
            init_adapter: None,
            checkpoint_dir: None,
            resume: None,
            targets: "all".to_owned(),
            neftune_alpha: 0.0,
            eval_every_steps: plan.eval_every_steps,
            save_every_steps: 0,
            checkpointing: CheckpointingMode::Auto,
            cuda_graph: true,
        }
    }
}

/// One side-by-side Before (base model) vs After (best adapted model) held-out sample.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BeforeAfterSample {
    /// Decoded prompt prefix shown to the model.
    pub prompt: String,
    /// Ground-truth target response from the held-out validation example.
    pub expected: String,
    /// Greedy completion from the frozen base model (`apply_lora = false`).
    pub base_output: String,
    /// Greedy completion from the best adapted model (`apply_lora = true`).
    pub tuned_output: String,
}

/// Structured live event emitted during [`run_sft_job`] (consumed by CLI stdout or Server SSE).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TrainJobEvent {
    /// Job initialized and split into train/val subsets.
    Started {
        /// Model architecture string.
        model_type: String,
        /// Number of training examples.
        train_examples: usize,
        /// Number of held-out validation examples.
        val_examples: usize,
        /// Planned optimizer steps across all epochs.
        total_steps: usize,
        /// Planned epochs.
        epochs: usize,
        /// LoRA rank `r`.
        rank: usize,
    },
    /// One optimizer step completed.
    Step {
        /// 1-based epoch index.
        epoch: usize,
        /// Total planned epochs.
        epochs: usize,
        /// Global optimizer step.
        step: u64,
        /// Planned total steps.
        total_steps: usize,
        /// Fractional progress (`0.0..=1.0`).
        progress: f64,
        /// Active learning rate.
        lr: f32,
        /// Mean NLL across the mini-batch.
        train_nll: f64,
        /// Global gradient L2 norm.
        grad_norm: f64,
        /// Instantaneous token throughput (`tok/s`).
        tok_per_sec: f64,
    },
    /// Held-out validation checkpoint evaluation (mid-epoch or end-of-epoch).
    Eval {
        /// 1-based epoch index.
        epoch: usize,
        /// Total planned epochs.
        epochs: usize,
        /// Global optimizer step at which validation ran.
        step: u64,
        /// Mean held-out validation NLL.
        val_nll: f64,
        /// Best held-out validation NLL seen so far.
        best_val_nll: f64,
        /// Whether this epoch improved the best snapshot.
        improved: bool,
        /// Whether early stopping triggered after this epoch.
        early_stopped: bool,
    },
    /// Side-by-side Before vs After comparison samples ready.
    Comparison {
        /// Evaluated held-out samples.
        samples: Vec<BeforeAfterSample>,
    },
    /// Job paused at step boundary to yield single-GPU compute to inference.
    Paused,
    /// Job resumed from paused state.
    Resumed,
    /// Training completed and PEFT adapter + `eval_report.json` exported.
    Completed {
        /// Output directory path.
        out_dir: String,
        /// Final training NLL.
        final_train_nll: f64,
        /// Best held-out validation NLL (`None` when validation disabled).
        best_val_nll: Option<f64>,
        /// Total wall-clock elapsed seconds.
        elapsed_secs: f64,
        /// Before vs After held-out comparison samples.
        comparisons: Vec<BeforeAfterSample>,
    },
}

/// Final summary report returned by [`run_sft_job`] and written to `<out_dir>/eval_report.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SftJobReport {
    /// Model architecture string.
    pub model_type: String,
    /// Output adapter directory.
    pub out_dir: String,
    /// Number of training examples used.
    pub train_examples: usize,
    /// Number of held-out validation examples used.
    pub val_examples: usize,
    /// Completed optimizer steps.
    pub steps_completed: u64,
    /// Completed epochs.
    pub epochs_completed: usize,
    /// Whether early stopping terminated training early.
    pub early_stopped: bool,
    /// Whether the job was cancelled via `cancel_flag`.
    pub cancelled: bool,
    /// Initial training NLL (step 1).
    pub initial_train_nll: f64,
    /// Final training NLL.
    pub final_train_nll: f64,
    /// Initial held-out validation NLL before training (`None` if no val set).
    pub initial_val_nll: Option<f64>,
    /// Best held-out validation NLL achieved (`None` if no val set).
    pub best_val_nll: Option<f64>,
    /// Total wall-clock seconds.
    pub elapsed_secs: f64,
    /// Before vs After held-out comparisons.
    pub comparisons: Vec<BeforeAfterSample>,
}

/// Deterministically splits `0..total` into `(train_indices, val_indices)` without copying any
/// examples (for zero-copy `mmap` streaming).
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn split_train_val_indices(
    total: usize,
    val_ratio: f32,
    seed: u64,
) -> (Vec<usize>, Vec<usize>) {
    if total < 4 || val_ratio <= 0.0 {
        return ((0..total).collect(), Vec::new());
    }
    let ratio = val_ratio.clamp(0.0, 0.4);
    let val_count = ((total as f32) * ratio).round().max(1.0) as usize;
    let val_count = val_count.min(total / 2);

    let mut indices: Vec<usize> = (0..total).collect();
    let mut rng = SplitMix64::new(seed ^ 0x517C_C1B7);
    rng.shuffle(&mut indices);

    let val = indices[..val_count].to_vec();
    let train = indices[val_count..].to_vec();
    (train, val)
}

/// Deterministically splits `examples` into `(train, val)` according to `val_ratio` (`0.0..0.5`).
#[must_use]
pub fn split_train_val(
    examples: &[CausalExample],
    val_ratio: f32,
    seed: u64,
) -> (Vec<CausalExample>, Vec<CausalExample>) {
    let (train_idx, val_idx) = split_train_val_indices(examples.len(), val_ratio, seed);
    let train = train_idx.into_iter().map(|i| examples[i].clone()).collect();
    let val = val_idx.into_iter().map(|i| examples[i].clone()).collect();
    (train, val)
}

fn cosine_schedule_lr(step: usize, total_steps: usize, warmup_steps: usize, peak_lr: f32) -> f32 {
    if total_steps <= 1 {
        return peak_lr;
    }
    #[allow(clippy::cast_precision_loss)]
    if step < warmup_steps {
        return peak_lr * ((step + 1) as f32 / warmup_steps.max(1) as f32);
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    #[allow(clippy::cast_precision_loss)]
    let progress = ((step - warmup_steps) as f64 / decay_steps as f64).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation)]
    let factor = (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos())) as f32;
    peak_lr * factor
}

/// Extracts `(prompt_ids, expected_completion_ids)` from a masked [`CausalExample`].
fn split_example_prompt_expected(ex: &CausalExample) -> Option<(Vec<u32>, Vec<u32>)> {
    let first_sup = ex.targets.iter().position(|&t| t != CCE_IGNORE_INDEX)?;
    let prompt_end = (first_sup + 1).min(ex.input_ids.len());
    if prompt_end == 0 {
        return None;
    }
    let prompt_ids = ex.input_ids[..prompt_end].to_vec();
    let expected_ids: Vec<u32> = ex.targets[first_sup..]
        .iter()
        .copied()
        .filter(|&t| t != CCE_IGNORE_INDEX)
        .collect();
    Some((prompt_ids, expected_ids))
}

fn eval_mean_nll_indices<B: TrainBackend, D: SftDataset + ?Sized>(
    trainer: &mut CausalLoraTrainer<B>,
    dataset: &D,
    indices: &[usize],
    apply_lora: bool,
) -> Result<f64> {
    if indices.is_empty() {
        return Ok(0.0);
    }
    let mut nll_sum = 0.0_f64;
    let mut tok_sum = 0_usize;
    for &idx in indices {
        let Some(ex) = dataset.get_example(idx) else {
            continue;
        };
        let out = trainer.forward_logprobs(&ex, apply_lora)?;
        if out.supervised_tokens > 0 {
            #[allow(clippy::cast_precision_loss)]
            {
                nll_sum += out.mean_nll * (out.supervised_tokens as f64);
            }
            tok_sum += out.supervised_tokens;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    Ok(if tok_sum > 0 {
        nll_sum / (tok_sum as f64)
    } else {
        0.0
    })
}

/// Runs a complete, cancellation-aware single-GPU SFT job streaming mini-batches directly from
/// any [`SftDataset`] (such as an `mmap`-backed [`crate::TokenizedDataset`]) without materializing
/// the full corpus in heap RAM.
///
/// # Errors
///
/// Returns [`LmTrainError`] on empty training data, GPU errors, or export I/O errors.
#[allow(clippy::too_many_lines, clippy::disallowed_methods)]
pub fn run_sft_job_dataset<B, D, E, F>(
    model: Arc<CausalLmModel<B>>,
    dataset: &D,
    explicit_eval: Option<&E>,
    cfg: &SftJobConfig,
    cancel_flag: &AtomicBool,
    mut on_event: F,
) -> Result<SftJobReport>
where
    B: TrainBackend,
    D: SftDataset + ?Sized,
    E: SftDataset + ?Sized,
    F: FnMut(TrainJobEvent),
{
    if dataset.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "SFT job requires at least 1 training example".to_owned(),
        ));
    }
    if cfg.epochs == 0 {
        return Err(LmTrainError::InvalidInput(
            "SFT job epochs must be >= 1".to_owned(),
        ));
    }

    let t0 = Instant::now();
    let has_explicit_eval = explicit_eval.is_some_and(|e| !e.is_empty());
    let (mut train_indices, internal_val_indices) = if has_explicit_eval {
        ((0..dataset.len()).collect(), Vec::new())
    } else {
        split_train_val_indices(dataset.len(), cfg.val_ratio, cfg.seed)
    };
    let explicit_val_indices: Vec<usize> =
        explicit_eval.map_or_else(Vec::new, |e| (0..e.len()).collect());
    let val_len = if has_explicit_eval {
        explicit_val_indices.len()
    } else {
        internal_val_indices.len()
    };

    let parsed_targets = LoraTarget::parse_spec(&cfg.targets)?;
    let lora_cfg = CausalLoraConfig {
        rank: cfg.rank,
        alpha: cfg.alpha,
        lora_plus_b_lr_ratio: cfg.lora_plus,
        optimizer_8bit: cfg.optim_8bit,
        weight_decay: cfg.weight_decay,
        grad_clip_norm: 1.0,
        targets: parsed_targets,
        layer_range: None,
        seed: cfg.seed,
        neftune_noise_alpha: cfg.neftune_alpha,
        checkpointing: cfg.checkpointing,
        cuda_graph: cfg.cuda_graph,
        ..Default::default()
    };
    let mut trainer = CausalLoraTrainer::new(Arc::clone(&model), lora_cfg)?;
    let mut start_epoch = 0_usize;
    if let Some(ref rdir) = cfg.resume
        && rdir.join("resume_meta.json").is_file()
    {
        let meta = trainer.load_state(rdir)?;
        start_epoch = meta.epoch.min(cfg.epochs);
    } else if let Some(ref adir) = cfg.init_adapter {
        trainer.load_peft(adir)?;
    }

    let batch_size = cfg.batch_size.max(1);
    let total_steps = train_indices.len().div_ceil(batch_size) * cfg.epochs;
    let warmup_steps = (total_steps / 10).max(1);

    on_event(TrainJobEvent::Started {
        model_type: model.config().model_type.clone(),
        train_examples: train_indices.len(),
        val_examples: val_len,
        total_steps,
        epochs: cfg.epochs,
        rank: cfg.rank,
    });

    // Materialize ONLY the small subset of examples used for Before vs After qualitative samples.
    let compare_examples: Vec<CausalExample> = if cfg.compare_samples == 0 {
        Vec::new()
    } else if has_explicit_eval {
        explicit_eval
            .map(|e| {
                (0..e.len().min(cfg.compare_samples))
                    .filter_map(|i| e.get_example(i))
                    .collect()
            })
            .unwrap_or_default()
    } else if !internal_val_indices.is_empty() {
        internal_val_indices
            .iter()
            .take(cfg.compare_samples)
            .filter_map(|&i| dataset.get_example(i))
            .collect()
    } else {
        train_indices
            .iter()
            .take(cfg.compare_samples)
            .filter_map(|&i| dataset.get_example(i))
            .collect()
    };

    let mut compare_prompts: Vec<(Vec<u32>, String, String, String)> = Vec::new();
    let mut sampler = if !compare_examples.is_empty() {
        let max_len = compare_examples
            .iter()
            .map(CausalExample::seq_len)
            .max()
            .unwrap_or(64)
            + cfg.compare_max_new_tokens.max(16);
        Some(CausalSampler::allocate(
            model.dev.as_ref(),
            model.config(),
            max_len,
        )?)
    } else {
        None
    };

    let eval_sampling = SamplingParams {
        max_new_tokens: cfg.compare_max_new_tokens.max(8),
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: model.config().eos_token_ids.clone(),
    };
    if let Some(ref mut smp) = sampler {
        let mut eval_rng = SplitMix64::new(cfg.seed ^ 0xBEEF);
        for ex in &compare_examples {
            if let Some((p_ids, exp_ids)) = split_example_prompt_expected(ex) {
                let base_roll = smp.generate_rollout(
                    &mut trainer,
                    &p_ids,
                    &eval_sampling,
                    false,
                    &mut eval_rng,
                )?;
                let prompt_txt = model.tokenizer().decode(&p_ids, true).unwrap_or_default();
                let exp_txt = model.tokenizer().decode(&exp_ids, true).unwrap_or_default();
                let base_txt = model
                    .tokenizer()
                    .decode(&base_roll.completion_ids, true)
                    .unwrap_or_default();
                compare_prompts.push((p_ids, prompt_txt, exp_txt, base_txt));
            }
        }
    }

    let mut best_snap = None;
    let initial_val_nll = if val_len > 0 {
        let nll = if let Some(ev) = explicit_eval.filter(|e| !e.is_empty()) {
            eval_mean_nll_indices(&mut trainer, ev, &explicit_val_indices, false)?
        } else {
            eval_mean_nll_indices(&mut trainer, dataset, &internal_val_indices, false)?
        };
        best_snap = Some(trainer.snapshot()?);
        Some(nll)
    } else {
        None
    };
    let mut best_val_nll = initial_val_nll;
    let mut stale_epochs = 0_usize;
    let mut early_stopped = false;
    let mut cancelled = false;
    let mut initial_train_nll = None;
    let mut final_train_nll = 0.0_f64;
    let mut epochs_completed = 0_usize;

    let mut active_mb = cfg.micro_batch.max(1);
    let metrics_writer = MetricsWriter::create(&cfg.out_dir).ok();
    let hw_envelope = HardwareComputeEnvelope::from_backend(model.dev.as_ref());
    let ckpt_save_dir = cfg.checkpoint_dir.as_ref().or(cfg.resume.as_ref());
    let mut last_eval_step: u64 = 0;
    let mut last_save_step: u64 = 0;

    for epoch in start_epoch..cfg.epochs {
        if cancel_flag.load(Ordering::Acquire) {
            cancelled = true;
            break;
        }
        let mut rng = SplitMix64::new(cfg.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut train_indices);

        for (chunk_idx, chunk) in train_indices.chunks(batch_size).enumerate() {
            if cancel_flag.load(Ordering::Acquire) {
                cancelled = true;
                break;
            }
            let step_t0 = Instant::now();
            trainer.zero_grad()?;

            // Stream ONLY this mini-batch's examples from `mmap` into host memory.
            let batch_examples: Vec<CausalExample> = chunk
                .iter()
                .filter_map(|&i| dataset.get_example(i))
                .collect();
            let local_indices: Vec<usize> = (0..batch_examples.len()).collect();

            let total_sup: usize = batch_examples
                .iter()
                .map(CausalExample::supervised_tokens)
                .sum();
            let total_toks: usize = batch_examples.iter().map(CausalExample::seq_len).sum();
            #[allow(clippy::cast_precision_loss)]
            let grad_scale = 1.0_f32 / (total_sup.max(1) as f32);

            let ((nll_sum, sup_sum, alloc_toks), used_mb) =
                run_with_oom_backoff(active_mb, |mb| {
                    let packs: Vec<Vec<usize>> = if cfg.pack_tokens > 0 {
                        pack_indices_by_token_budget(
                            &local_indices,
                            &batch_examples,
                            cfg.pack_tokens,
                            mb,
                        )
                    } else {
                        local_indices.chunks(mb).map(<[usize]>::to_vec).collect()
                    };
                    let mut acc_nll = 0.0_f64;
                    let mut acc_sup = 0_usize;
                    let mut acc_alloc = 0_usize;
                    let graph_on = trainer.step_graph_stats().enabled;
                    for pack in &packs {
                        let refs: Vec<&CausalExample> =
                            pack.iter().filter_map(|&i| batch_examples.get(i)).collect();
                        let pack_active: usize = refs.iter().map(|e| e.seq_len()).sum();
                        acc_alloc += if graph_on {
                            bucket_token_len(pack_active)
                        } else {
                            pack_active
                        };
                        let stats = trainer.forward_backward_sft_batch(&refs, grad_scale)?;
                        for st in stats {
                            #[allow(clippy::cast_precision_loss)]
                            {
                                acc_nll += st.mean_nll * (st.supervised_tokens as f64);
                            }
                            acc_sup += st.supervised_tokens;
                        }
                    }
                    Ok((acc_nll, acc_sup, acc_alloc))
                })?;
            active_mb = used_mb;

            let step_idx = usize::try_from(trainer.step()).unwrap_or(usize::MAX);
            let lr = cosine_schedule_lr(step_idx, total_steps, warmup_steps, cfg.lr);
            let opt = trainer.optim_step(lr)?;
            #[allow(clippy::cast_precision_loss)]
            let mean_nll = if sup_sum > 0 {
                nll_sum / (sup_sum as f64)
            } else {
                0.0
            };
            if initial_train_nll.is_none() {
                initial_train_nll = Some(mean_nll);
            }
            final_train_nll = mean_nll;

            let step_secs = step_t0.elapsed().as_secs_f64().max(1e-6);
            #[allow(clippy::cast_precision_loss)]
            let tok_per_sec = (total_toks as f64) / step_secs;
            #[allow(clippy::cast_precision_loss)]
            let progress = ((opt.step as f64) / (total_steps.max(1) as f64)).clamp(0.0, 1.0);

            if let Some(ref mw) = metrics_writer {
                let seg_lens: Vec<usize> =
                    batch_examples.iter().map(CausalExample::seq_len).collect();
                let compute_tel = estimate_step_compute_telemetry(
                    model.config(),
                    &seg_lens,
                    alloc_toks,
                    step_secs,
                    hw_envelope,
                    true,
                    trainer.trainable_param_count(),
                    model.memory_bytes(),
                    trainer.resolved_checkpointing() != CheckpointingMode::Off,
                );
                let sg = trainer.step_graph_stats();
                let mut rec = MetricRecord::new(opt.step, epoch + 1, "train");
                rec.nll = Some(mean_nll);
                rec.lr = Some(opt.lr);
                rec.grad_norm = Some(f64::from(opt.grad_norm));
                rec.tok_per_sec = Some(tok_per_sec);
                rec.effective_token_ratio = Some(compute_tel.effective_token_ratio);
                rec.estimated_mfu_pct = Some(compute_tel.estimated_mfu_pct);
                rec.estimated_hbm_bw_pct = Some(compute_tel.estimated_hbm_bw_pct);
                rec.cuda_graph_captures = Some(sg.captures);
                rec.cuda_graph_replays = Some(sg.replays());
                let _ = mw.append(&rec);
            }

            on_event(TrainJobEvent::Step {
                epoch: epoch + 1,
                epochs: cfg.epochs,
                step: opt.step,
                total_steps,
                progress,
                lr: opt.lr,
                train_nll: mean_nll,
                grad_norm: f64::from(opt.grad_norm),
                tok_per_sec,
            });

            if cfg.eval_every_steps > 0
                && val_len > 0
                && opt.step > 0
                && opt.step.is_multiple_of(cfg.eval_every_steps as u64)
            {
                let val_nll = if let Some(ev) = explicit_eval.filter(|e| !e.is_empty()) {
                    eval_mean_nll_indices(&mut trainer, ev, &explicit_val_indices, true)?
                } else {
                    eval_mean_nll_indices(&mut trainer, dataset, &internal_val_indices, true)?
                };
                last_eval_step = opt.step;
                let improved = best_val_nll.is_none_or(|b| val_nll < b - 1e-4);
                if improved {
                    best_val_nll = Some(val_nll);
                    best_snap = Some(trainer.snapshot()?);
                    stale_epochs = 0;
                } else {
                    stale_epochs += 1;
                }
                if cfg.early_stop_patience > 0 && stale_epochs >= cfg.early_stop_patience {
                    early_stopped = true;
                }
                if let Some(ref mw) = metrics_writer {
                    let mut rec = MetricRecord::new(opt.step, epoch + 1, "eval");
                    rec.nll = Some(val_nll);
                    let _ = mw.append(&rec);
                }
                on_event(TrainJobEvent::Eval {
                    epoch: epoch + 1,
                    epochs: cfg.epochs,
                    step: opt.step,
                    val_nll,
                    best_val_nll: best_val_nll.unwrap_or(val_nll),
                    improved,
                    early_stopped,
                });
                if early_stopped {
                    break;
                }
            }

            if cfg.save_every_steps > 0
                && opt.step > 0
                && opt.step.is_multiple_of(cfg.save_every_steps as u64)
                && let Some(cdir) = ckpt_save_dir
            {
                let _ = trainer.save_state(cdir, epoch, chunk_idx + 1, rng.state());
                last_save_step = opt.step;
            }
        }

        if cancelled {
            break;
        }
        epochs_completed = epoch + 1;

        if early_stopped {
            if let Some(cdir) = ckpt_save_dir
                && trainer.step() != last_save_step
            {
                let _ = trainer.save_state(cdir, epoch + 1, 0, rng.state());
            }
            break;
        }

        if val_len > 0 && trainer.step() != last_eval_step {
            let val_nll = if let Some(ev) = explicit_eval.filter(|e| !e.is_empty()) {
                eval_mean_nll_indices(&mut trainer, ev, &explicit_val_indices, true)?
            } else {
                eval_mean_nll_indices(&mut trainer, dataset, &internal_val_indices, true)?
            };
            last_eval_step = trainer.step();
            let improved = best_val_nll.is_none_or(|b| val_nll < b - 1e-4);
            if improved {
                best_val_nll = Some(val_nll);
                best_snap = Some(trainer.snapshot()?);
                stale_epochs = 0;
            } else {
                stale_epochs += 1;
            }
            if cfg.early_stop_patience > 0 && stale_epochs >= cfg.early_stop_patience {
                early_stopped = true;
            }
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(trainer.step(), epoch + 1, "eval");
                rec.nll = Some(val_nll);
                let _ = mw.append(&rec);
            }
            on_event(TrainJobEvent::Eval {
                epoch: epoch + 1,
                epochs: cfg.epochs,
                step: trainer.step(),
                val_nll,
                best_val_nll: best_val_nll.unwrap_or(val_nll),
                improved,
                early_stopped,
            });
            if early_stopped {
                break;
            }
        }

        if let Some(cdir) = ckpt_save_dir
            && trainer.step() != last_save_step
        {
            let _ = trainer.save_state(cdir, epoch + 1, 0, rng.state());
            last_save_step = trainer.step();
        }
    }

    // Restore best validation snapshot (if one was captured) before exporting & comparing
    if let Some(ref snap) = best_snap {
        trainer.restore_snapshot(snap)?;
    }

    let mut comparisons = Vec::with_capacity(compare_prompts.len());
    if let Some(ref mut smp) = sampler {
        let mut eval_rng = SplitMix64::new(cfg.seed ^ 0xBEEF);
        for (p_ids, prompt, expected, base_output) in compare_prompts {
            let tuned_roll =
                smp.generate_rollout(&mut trainer, &p_ids, &eval_sampling, true, &mut eval_rng)?;
            let tuned_output = model
                .tokenizer()
                .decode(&tuned_roll.completion_ids, true)
                .unwrap_or_default();
            comparisons.push(BeforeAfterSample {
                prompt,
                expected,
                base_output,
                tuned_output,
            });
        }
        if !comparisons.is_empty() {
            on_event(TrainJobEvent::Comparison {
                samples: comparisons.clone(),
            });
        }
    }

    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    trainer.export_peft(&cfg.out_dir, "sft-job")?;
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }

    let elapsed_secs = t0.elapsed().as_secs_f64();
    let report = SftJobReport {
        model_type: model.config().model_type.clone(),
        out_dir: cfg.out_dir.display().to_string(),
        train_examples: train_indices.len(),
        val_examples: val_len,
        steps_completed: trainer.step(),
        epochs_completed,
        early_stopped,
        cancelled,
        initial_train_nll: initial_train_nll.unwrap_or(final_train_nll),
        final_train_nll,
        initial_val_nll,
        best_val_nll,
        elapsed_secs,
        comparisons: comparisons.clone(),
    };

    // Persist human- & UI-readable eval report + HuggingFace Model Card (`README.md`) +
    // `train_config.json` right alongside the PEFT adapter.
    write_eval_report(&cfg.out_dir, &report)?;
    let quant_label = match model.layers.first().map(|l| &l.q_proj) {
        Some(crate::model::LinearWeight::Quant(q)) if q.bits == 4 => "q4",
        Some(crate::model::LinearWeight::Quant(_)) => "q8",
        _ => "bf16",
    };
    let _ = write_model_card(
        &cfg.out_dir,
        &ModelCardSpec {
            mode: "sft".to_owned(),
            base_model: model.config().model_type.clone(),
            quant: quant_label.to_owned(),
            rank: cfg.rank,
            alpha: cfg.alpha,
            epochs: epochs_completed,
            steps: trainer.step(),
            lr: cfg.lr,
            train_examples: train_indices.len(),
            val_examples: val_len,
            initial_loss: report.initial_train_nll,
            final_loss: report.final_train_nll,
            best_val_nll,
            elapsed_secs,
            comparisons: comparisons.clone(),
        },
    );

    on_event(TrainJobEvent::Completed {
        out_dir: report.out_dir.clone(),
        final_train_nll,
        best_val_nll,
        elapsed_secs,
        comparisons,
    });
    Ok(report)
}

/// Runs a complete, cancellation-aware single-GPU SFT job over an in-memory slice of
/// [`CausalExample`]. For large datasets, prefer [`run_sft_job_dataset`] with an `mmap`-backed
/// [`crate::TokenizedDataset`].
///
/// # Errors
///
/// Returns [`LmTrainError`] on empty training data, GPU errors, or export I/O errors.
pub fn run_sft_job<B, F>(
    model: Arc<CausalLmModel<B>>,
    examples: &[CausalExample],
    explicit_eval: Option<&[CausalExample]>,
    cfg: &SftJobConfig,
    cancel_flag: &AtomicBool,
    on_event: F,
) -> Result<SftJobReport>
where
    B: TrainBackend,
    F: FnMut(TrainJobEvent),
{
    run_sft_job_dataset(model, examples, explicit_eval, cfg, cancel_flag, on_event)
}

#[allow(clippy::disallowed_methods)]
fn write_eval_report(out_dir: &Path, report: &SftJobReport) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(report)?;
    std::fs::write(out_dir.join("eval_report.json"), bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_derive_sensible_single_gpu_auto_sft_configs() {
        let small = derive_auto_sft_config(30, 8 * GIB, 1024);
        assert_eq!(small.recommended_model, "qwen3-0.6b");
        assert_eq!(small.rank, 8);
        assert_eq!(small.epochs, 5);
        assert!(small.optim_8bit);
        assert!(matches!(small.quant, BaseQuantMode::Q4 { .. }));

        let medium = derive_auto_sft_config(200, 24 * GIB, 2048);
        assert_eq!(medium.recommended_model, "qwen3-1.7b");
        assert_eq!(medium.rank, 16);
        assert_eq!(medium.epochs, 3);
        assert_eq!(medium.pack_tokens, 2048);

        let bf16_tiny = derive_auto_sft_config(100, 24 * GIB, 1024);
        assert_eq!(bf16_tiny.quant, BaseQuantMode::Bf16);
        assert_eq!(bf16_tiny.eval_every_steps, 0);

        let large = derive_auto_sft_config(10_000, 24 * GIB, 2048);
        assert_eq!(large.eval_every_steps, 200);
    }

    #[test]
    fn test_should_split_train_val_deterministically() {
        let exs: Vec<CausalExample> = (0..20)
            .map(|i| CausalExample {
                input_ids: vec![1, i as u32 + 2, 3],
                targets: vec![CCE_IGNORE_INDEX, 3, CCE_IGNORE_INDEX],
            })
            .collect();
        let (tr1, va1) = split_train_val(&exs, 0.1, 42);
        let (tr2, va2) = split_train_val(&exs, 0.1, 42);
        assert_eq!(tr1.len(), 18);
        assert_eq!(va1.len(), 2);
        assert_eq!(tr1, tr2);
        assert_eq!(va1, va2);
    }
}
