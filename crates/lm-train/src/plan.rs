//! Zero-allocation static VRAM, step-count, and wall-time training planner (`tensa train --plan`,
//! `clade:RES-241`, Stage C).
//!
//! Reads only `config.json` (and optional dataset line counts) without opening a GPU context or
//! loading any model tensors, producing an exact byte-level breakdown matching
//! [`crate::CausalLmModel`] and [`crate::CausalLoraTrainer`].
#![forbid(unsafe_code)]

use std::path::Path;

use serde::{Deserialize, Serialize};
use tensa_ops::ADAMW_Q8_BLOCK_SIZE;

use crate::{
    config::CausalLmConfig,
    error::{LmTrainError, Result},
    lora::LoraTarget,
    model::BaseQuantMode,
};

const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * 1024 * 1024;

/// High-level training mode being planned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainPlanMode {
    /// Full-sequence supervised fine-tuning.
    Sft,
    /// Zero-copy Direct Preference Optimization.
    Dpo,
    /// Single-process generative GRPO / RLOO / Dr. GRPO.
    Grpo,
    /// Truncated-depth calibrated Model Router.
    Router,
    /// Bidirectional cross-encoder listwise reranker.
    Reranker,
    /// Learnable K-slot prefix Context Cartridge.
    Cartridge,
}

/// Recommended execution target selected by the planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecommendedTarget {
    /// Fits comfortably on the local GPU / Apple Silicon unified memory.
    Local,
    /// Fits on a single 16 GiB GPU (e.g. NVIDIA Tesla T4).
    KaggleT4,
    /// Requires a single 24 GiB GPU (e.g. NVIDIA L4).
    ColabL4,
    /// Requires a single 40–80 GiB GPU (e.g. NVIDIA A100 / H100).
    ColabA100,
    /// Exceeds single-GPU 80 GiB budget; reduce quant/rank/micro_batch.
    Oversized,
}

/// Static inputs describing a proposed training run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainPlanRequest {
    /// Training algorithm mode.
    pub mode: TrainPlanMode,
    /// Frozen base quantization mode.
    pub quant: BaseQuantMode,
    /// LoRA rank `r` (ignored for `Router` / `Cartridge`).
    pub rank: usize,
    /// Adapted linear projections.
    pub targets: Vec<LoraTarget>,
    /// Optional layer range `[start, end)`.
    pub layer_range: Option<(usize, usize)>,
    /// Enable 8-bit block-quantized AdamW (`3.94x` smaller optimizer state).
    pub optim_8bit: bool,
    /// Number of training examples / prompts.
    pub num_examples: usize,
    /// Number of epochs.
    pub epochs: usize,
    /// Effective mini-batch size.
    pub batch_size: usize,
    /// Packed GPU micro-batch size.
    pub micro_batch: usize,
    /// Maximum sequence length in tokens.
    pub max_seq_len: usize,
    /// GRPO rollouts per prompt (`G`), or `1` for non-GRPO modes.
    pub group_size: usize,
    /// Cartridge learnable prefix slots (`K`), or `0` for non-cartridge modes.
    pub cartridge_slots: usize,
    /// Router truncated depth (`N`), or `0` for full depth.
    pub router_layers: usize,
    /// Local GPU usable memory budget in bytes (e.g., `recommended_max_working_set_bytes`), or `0`
    /// when unknown.
    pub local_vram_budget_bytes: usize,
}

/// Complete byte-accurate static VRAM, step, and runtime estimate.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingPlan {
    /// Planned mode.
    pub mode: TrainPlanMode,
    /// Model family string (`qwen2`, `qwen3`, `llama`, `mistral`).
    pub model_type: String,
    /// Model layer count.
    pub num_layers: usize,
    /// Hidden size `D`.
    pub hidden_size: usize,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Quantization mode string.
    pub quant: BaseQuantMode,
    /// Frozen embedding + LM-head bytes.
    pub embed_and_head_bytes: usize,
    /// Frozen linear projection bytes across layers.
    pub linear_weight_bytes: usize,
    /// Norm & bias constant bytes.
    pub norm_and_bias_bytes: usize,
    /// Total frozen base model bytes.
    pub base_model_bytes: usize,
    /// Trainable parameter count.
    pub trainable_params: usize,
    /// Trainable weights + gradients bytes.
    pub trainable_weight_and_grad_bytes: usize,
    /// Optimizer state bytes (FP32 or 8-bit block-quantized AdamW).
    pub optimizer_state_bytes: usize,
    /// Activation checkpoints + backward scratch workspace bytes.
    pub activation_scratch_bytes: usize,
    /// Fixed `1.00 MiB` Apple CCE workspace bytes.
    pub cce_scratch_bytes: usize,
    /// Peak logits buffer bytes *saved* compared to materializing `[packed_s, V]` FP32 logits.
    pub cce_saved_logits_bytes: usize,
    /// Total estimated peak GPU VRAM bytes (including 10% runtime safety headroom).
    pub peak_vram_bytes: usize,
    /// Packed tokens per GPU micro-batch (`micro_batch * max_seq_len`).
    pub packed_tokens_per_micro_batch: usize,
    /// Total optimizer steps across all epochs.
    pub total_steps: usize,
    /// Estimated total processed tokens across the full run.
    pub total_tokens: usize,
    /// Estimated wall-clock seconds on Apple Silicon M-series (Metal 4 NAX).
    pub est_seconds_apple_silicon: f64,
    /// Estimated wall-clock seconds on NVIDIA Tesla T4 (`sm_75`).
    pub est_seconds_nvidia_t4: f64,
    /// Estimated wall-clock seconds on NVIDIA L4 (`sm_89`).
    pub est_seconds_nvidia_l4: f64,
    /// Recommended execution target.
    pub recommended_target: RecommendedTarget,
    /// Human-readable recommendation notes.
    pub notes: Vec<String>,
}

impl TrainingPlan {
    /// Renders a concise, human-readable summary table for CLI output.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn format_table(&self) -> String {
        let gib = |b: usize| (b as f64) / (GIB as f64);
        let mib = |b: usize| (b as f64) / (MIB as f64);
        let mut s = String::new();
        s.push_str(&format!(
            "tensa train --plan | mode={:?} | model={} ({}L D={} V={}) | quant={:?}\n",
            self.mode,
            self.model_type,
            self.num_layers,
            self.hidden_size,
            self.vocab_size,
            self.quant
        ));
        s.push_str(&format!(
            "  Frozen base      : {:>6.2} GiB (embed/head={:.2} GiB, linear={:.2} GiB, \
             norms={:.1} MiB)\n",
            gib(self.base_model_bytes),
            gib(self.embed_and_head_bytes),
            gib(self.linear_weight_bytes),
            mib(self.norm_and_bias_bytes),
        ));
        s.push_str(&format!(
            "  Trainable params : {:>6.2} M  (weights+grads={:.1} MiB, optimizer={:.1} MiB)\n",
            self.trainable_params as f64 / 1e6,
            mib(self.trainable_weight_and_grad_bytes),
            mib(self.optimizer_state_bytes),
        ));
        s.push_str(&format!(
            "  Activations + CCE: {:>6.1} MiB (scratch={:.1} MiB, Apple CCE={:.2} MiB; saved \
             {:.2} GiB vs full logits)\n",
            mib(self.activation_scratch_bytes + self.cce_scratch_bytes),
            mib(self.activation_scratch_bytes),
            mib(self.cce_scratch_bytes),
            gib(self.cce_saved_logits_bytes),
        ));
        s.push_str(&format!(
            "  Peak VRAM (+10%) : {:>6.2} GiB | steps={} | tokens={} | packed_s={}\n",
            gib(self.peak_vram_bytes),
            self.total_steps,
            self.total_tokens,
            self.packed_tokens_per_micro_batch,
        ));
        s.push_str(&format!(
            "  Est. wall-time   : Apple Silicon ~{:.1}s | Single T4 16G ~{:.1}s | Single L4 24G \
             ~{:.1}s\n",
            self.est_seconds_apple_silicon, self.est_seconds_nvidia_t4, self.est_seconds_nvidia_l4,
        ));
        s.push_str(&format!(
            "  Recommended      : {:?}\n",
            self.recommended_target
        ));
        for note in &self.notes {
            s.push_str(&format!("  Note             : {note}\n"));
        }
        s
    }
}

fn quantized_weight_bytes(out_dim: usize, in_dim: usize, mode: BaseQuantMode) -> usize {
    let params = out_dim.saturating_mul(in_dim);
    match mode {
        BaseQuantMode::Bf16 => params.saturating_mul(2),
        BaseQuantMode::Q8 { group_size } => {
            let g = (group_size as usize).max(1);
            let groups = out_dim.saturating_mul(in_dim.div_ceil(g));
            // 1 byte/param + 4 bytes (f16 scale + f16 bias) per group
            params.saturating_add(groups.saturating_mul(4))
        }
        BaseQuantMode::Q4 { group_size } => {
            let g = (group_size as usize).max(1);
            let groups = out_dim.saturating_mul(in_dim.div_ceil(g));
            // 0.5 byte/param + 4 bytes (f16 scale + f16 bias) per group
            params.div_ceil(2).saturating_add(groups.saturating_mul(4))
        }
        BaseQuantMode::DynamicQ4 { group_size } => {
            // Exact layer-aware calculation happens in `estimate_training_plan` via
            // `resolve_for_layer`; fallback here treats an unresolved matrix as Q4.
            quantized_weight_bytes(out_dim, in_dim, BaseQuantMode::Q4 { group_size })
        }
    }
}

/// Counts examples in a dataset file or directory with minimal I/O:
/// - `*.tok.safetensors`: reads only the `< 1 KiB` JSON header (`O(1)`).
/// - `*.parquet` (or directory of `*.parquet` shards): sums Parquet footer row counts (`O(1)`).
/// - `*.jsonl` / `*.csv` / `*.tsv` / directories: streams line counts without loading into RAM.
///
/// # Errors
///
/// Returns [`LmTrainError`] if the path cannot be inspected or read.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn count_jsonl_examples(path: &Path) -> Result<usize> {
    use std::io::{BufRead, BufReader};

    if crate::tok_cache::is_tok_safetensors_path(path) {
        return Ok(crate::tok_cache::TokenizedDataset::read_header_meta(path)?.num_examples);
    }
    if let Ok(Some(rows)) = crate::data::count_parquet_rows(path) {
        return Ok(rows);
    }

    let meta = std::fs::metadata(path)?;
    if meta.is_dir() {
        let mut total = 0_usize;
        for entry in std::fs::read_dir(path)?.flatten() {
            let p = entry.path();
            if p.is_file() {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();
                if matches!(ext.as_str(), "jsonl" | "json") {
                    total = total.saturating_add(count_jsonl_examples(&p)?);
                } else if matches!(ext.as_str(), "csv" | "tsv") {
                    total = total.saturating_add(count_jsonl_examples(&p)?.saturating_sub(1));
                } else if matches!(ext.as_str(), "md" | "txt") {
                    total = total.saturating_add(1);
                }
            }
        }
        return Ok(total);
    }

    let file = std::fs::File::open(path)?;
    let reader = BufReader::new(file);
    let mut count = 0_usize;
    for line in reader.lines() {
        if !line?.trim().is_empty() {
            count += 1;
        }
    }
    Ok(count)
}

/// Computes a byte-accurate static training plan from `cfg` and `req` (zero GPU allocations).
///
/// # Errors
///
/// Returns [`LmTrainError::Config`] on invalid request dimensions.
#[allow(clippy::cast_precision_loss)]
pub fn estimate_training_plan(
    cfg: &CausalLmConfig,
    req: &TrainPlanRequest,
) -> Result<TrainingPlan> {
    if req.batch_size == 0 || req.micro_batch == 0 || req.max_seq_len == 0 {
        return Err(LmTrainError::Config(
            "batch_size, micro_batch, and max_seq_len must be >= 1".to_owned(),
        ));
    }

    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let inter = cfg.intermediate_size;
    let v = cfg.vocab_size;
    let effective_layers = if matches!(req.mode, TrainPlanMode::Router | TrainPlanMode::Reranker)
        && req.router_layers > 0
    {
        req.router_layers.min(cfg.num_hidden_layers)
    } else {
        cfg.num_hidden_layers
    };

    // 1. Frozen base weights
    let embed_bytes = v.saturating_mul(d).saturating_mul(2);
    let head_bytes = if cfg.tie_word_embeddings
        || matches!(req.mode, TrainPlanMode::Router | TrainPlanMode::Reranker)
    {
        0
    } else {
        embed_bytes
    };
    let embed_and_head_bytes = embed_bytes.saturating_add(head_bytes);

    let mut linear_weight_bytes = 0_usize;
    let total_layers = cfg.num_hidden_layers;
    for l in 0..effective_layers {
        let q = |proj: &str| req.quant.resolve_for_layer(l, total_layers, proj);
        let layer_linear = quantized_weight_bytes(q_dim, d, q("q_proj"))
            .saturating_add(quantized_weight_bytes(kv_dim, d, q("k_proj")))
            .saturating_add(quantized_weight_bytes(kv_dim, d, q("v_proj")))
            .saturating_add(quantized_weight_bytes(d, q_dim, q("o_proj")))
            .saturating_add(quantized_weight_bytes(inter, d, q("gate_proj")))
            .saturating_add(quantized_weight_bytes(inter, d, q("up_proj")))
            .saturating_add(quantized_weight_bytes(d, inter, q("down_proj")));
        linear_weight_bytes = linear_weight_bytes.saturating_add(layer_linear);
    }

    let per_layer_norm = (2 * d + 2 * cfg.head_dim) * 2;
    let norm_and_bias_bytes = per_layer_norm
        .saturating_mul(effective_layers)
        .saturating_add(d * 2);
    let base_model_bytes = embed_and_head_bytes
        .saturating_add(linear_weight_bytes)
        .saturating_add(norm_and_bias_bytes);

    // 2. Trainable parameters & optimizer state
    let (trainable_params, trainable_weight_and_grad_bytes, optimizer_state_bytes) = match req.mode
    {
        TrainPlanMode::Router => {
            // 2-layer calibrated MLP head on hidden size D -> 128 -> M (assume M=8 default)
            let params = d * 128 + 128 + 128 * 8 + 8;
            (params, params * 8, params * 8)
        }
        TrainPlanMode::Reranker => {
            // Bidirectional truncated backbone + scalar scoring head
            let layer_params = d * q_dim + 2 * d * kv_dim + q_dim * d + 3 * d * inter + 2 * d;
            let params = v
                .saturating_mul(d)
                .saturating_add(layer_params.saturating_mul(effective_layers))
                .saturating_add(2 * d + 1);
            let wg = params.saturating_mul(10);
            let opt = if req.optim_8bit {
                let blocks = params.div_ceil(ADAMW_Q8_BLOCK_SIZE);
                params.next_multiple_of(4) * 2 + blocks * 8
            } else {
                params.saturating_mul(8)
            };
            (params, wg, opt)
        }
        TrainPlanMode::Cartridge => {
            let slots = req.cartridge_slots.max(1);
            let params = slots.saturating_mul(d);
            // FP32 master + BF16 copy + FP32 grad = 10 B/param
            let wg = params.saturating_mul(10);
            let opt = if req.optim_8bit {
                let blocks = params.div_ceil(ADAMW_Q8_BLOCK_SIZE);
                params.next_multiple_of(4) * 2 + blocks * 8
            } else {
                params.saturating_mul(8)
            };
            (params, wg, opt)
        }
        TrainPlanMode::Sft | TrainPlanMode::Dpo | TrainPlanMode::Grpo => {
            let (l_start, l_end) = req.layer_range.unwrap_or((0, cfg.num_hidden_layers));
            let adapted_layers = l_end.saturating_sub(l_start).min(cfg.num_hidden_layers);
            let r = req.rank;
            let targets = if req.targets.is_empty() {
                LoraTarget::all()
            } else {
                req.targets.clone()
            };
            let mut per_layer_params = 0_usize;
            for t in &targets {
                let (in_d, out_d) = match t {
                    LoraTarget::QProj => (d, q_dim),
                    LoraTarget::KProj | LoraTarget::VProj => (d, kv_dim),
                    LoraTarget::OProj => (q_dim, d),
                    LoraTarget::GateProj | LoraTarget::UpProj => (d, inter),
                    LoraTarget::DownProj => (inter, d),
                };
                per_layer_params += r * in_d + out_d * r;
            }
            let params = per_layer_params.saturating_mul(adapted_layers);
            // FP32 master (4) + BF16 compute (2) + FP32 grad (4) = 10 B/param
            let wg = params.saturating_mul(10);
            let opt = if req.optim_8bit {
                let blocks = params.div_ceil(ADAMW_Q8_BLOCK_SIZE);
                params.next_multiple_of(4) * 2 + blocks * 8
            } else {
                params.saturating_mul(8)
            };
            (params, wg, opt)
        }
    };

    // 3. Activation checkpointing + scratch + Apple CCE
    let packed_s = req
        .micro_batch
        .saturating_mul(req.max_seq_len)
        .saturating_add(req.cartridge_slots)
        .max(16);
    let max_proj = d.max(q_dim).max(kv_dim).max(inter);
    let activation_scratch_bytes = if req.mode == TrainPlanMode::Router {
        // Forward-only scratch (no layer checkpoints or backward buffers)
        packed_s * (d * 8 + q_dim * 4 + kv_dim * 4 + inter * 3) * 2
    } else {
        let checkpoints = effective_layers
            .saturating_mul(packed_s)
            .saturating_mul(d * 2);
        let fwd_bwd = packed_s.saturating_mul(
            d * 14
                + q_dim * 12
                + kv_dim * 16
                + inter * 12
                + cfg.num_attention_heads * 8
                + req.rank.max(1) * 4
                + max_proj * 2
                + 8,
        );
        let norm_partial = (effective_layers * 14 * 64).max(4096) * 4;
        checkpoints
            .saturating_add(fwd_bwd)
            .saturating_add(norm_partial)
    };
    let cce_scratch_bytes = if req.mode == TrainPlanMode::Router {
        0
    } else {
        // 128 * 4096 * 2 B = 1.00 MiB fixed Apple CCE tile scratch
        MIB
    };
    let cce_saved_logits_bytes = if req.mode == TrainPlanMode::Router {
        0
    } else {
        packed_s
            .saturating_mul(v)
            .saturating_mul(4)
            .saturating_sub(cce_scratch_bytes)
    };

    let raw_total = base_model_bytes
        .saturating_add(trainable_weight_and_grad_bytes)
        .saturating_add(optimizer_state_bytes)
        .saturating_add(activation_scratch_bytes)
        .saturating_add(cce_scratch_bytes);
    // Add 10% runtime fragmentation & allocator headroom
    let peak_vram_bytes = raw_total.saturating_add(raw_total / 10);

    // 4. Steps, tokens & empirical wall-clock model (calibrated to M5 Pro & T4 1.5B packed runs)
    let examples = req.num_examples.max(1);
    let epochs = req.epochs.max(1);
    let steps_per_epoch = examples.div_ceil(req.batch_size);
    let total_steps = steps_per_epoch.saturating_mul(epochs);
    let mult = match req.mode {
        TrainPlanMode::Dpo => 2,
        TrainPlanMode::Grpo => req.group_size.max(2),
        _ => 1,
    };
    let total_tokens = examples
        .saturating_mul(epochs)
        .saturating_mul(req.max_seq_len)
        .saturating_mul(mult);

    // Scale throughput inversely with active parameter count relative to 1.5B reference
    // (1.5B packed mb=4 measured: ~500 tok/s on M5 Pro, ~300 tok/s on T4, ~750 tok/s on L4).
    let linear_params_ref = 1_500_000_000.0_f64;
    let model_lin_params = (effective_layers as f64)
        * ((d * q_dim + 2 * d * kv_dim + q_dim * d + 3 * d * inter) as f64);
    let size_scale = (linear_params_ref / model_lin_params.max(50_000_000.0)).clamp(0.05, 8.0);
    let mode_factor = match req.mode {
        TrainPlanMode::Router => 4.0,
        TrainPlanMode::Reranker => 1.2,
        TrainPlanMode::Grpo => 0.45,
        TrainPlanMode::Dpo => 0.85,
        TrainPlanMode::Cartridge => 0.95,
        TrainPlanMode::Sft => 1.0,
    };
    let pack_gain = (req.micro_batch.min(8) as f64).powf(0.55);
    let tps_m5 = (230.0 * pack_gain * size_scale * mode_factor).max(10.0);
    let tps_t4 = (140.0 * pack_gain * size_scale * mode_factor).max(8.0);
    let tps_l4 = (340.0 * pack_gain * size_scale * mode_factor).max(15.0);

    let est_seconds_apple_silicon = (total_tokens as f64) / tps_m5;
    let est_seconds_nvidia_t4 = (total_tokens as f64) / tps_t4;
    let est_seconds_nvidia_l4 = (total_tokens as f64) / tps_l4;

    let mut notes = Vec::new();
    let local_budget = if req.local_vram_budget_bytes > 0 {
        req.local_vram_budget_bytes
    } else {
        // Conservative default when no GPU probe was supplied
        16 * GIB
    };
    let recommended_target = if peak_vram_bytes <= (local_budget * 85) / 100 {
        notes.push(format!(
            "Fits comfortably within local GPU budget ({:.2} GiB / {:.2} GiB).",
            peak_vram_bytes as f64 / GIB as f64,
            local_budget as f64 / GIB as f64,
        ));
        RecommendedTarget::Local
    } else if peak_vram_bytes <= 14 * GIB + 512 * MIB {
        notes.push(
            "Exceeds local budget; fits a single 16 GiB GPU (e.g. NVIDIA T4, <= 14.5 GiB)."
                .to_owned(),
        );
        RecommendedTarget::KaggleT4
    } else if peak_vram_bytes <= 22 * GIB {
        notes.push(
            "Fits a single 24 GiB GPU (e.g. NVIDIA L4); enable --quant q4 --optim-8bit to shrink \
             further."
                .to_owned(),
        );
        RecommendedTarget::ColabL4
    } else if peak_vram_bytes <= 76 * GIB {
        notes.push("Requires a single 80 GiB GPU (e.g. NVIDIA A100 / H100).".to_owned());
        RecommendedTarget::ColabA100
    } else {
        notes.push(
            "Exceeds 80 GiB single-GPU budget; reduce --micro-batch, --max-seq-len, or use \
             --quant q4."
                .to_owned(),
        );
        RecommendedTarget::Oversized
    };

    if req.quant == BaseQuantMode::Bf16 && peak_vram_bytes > 8 * GIB {
        notes.push(
            "Tip: `--quant q4 --optim-8bit` cuts frozen linear + optimizer VRAM by ~3.6x."
                .to_owned(),
        );
    }

    Ok(TrainingPlan {
        mode: req.mode,
        model_type: cfg.model_type.clone(),
        num_layers: effective_layers,
        hidden_size: d,
        vocab_size: v,
        quant: req.quant,
        embed_and_head_bytes,
        linear_weight_bytes,
        norm_and_bias_bytes,
        base_model_bytes,
        trainable_params,
        trainable_weight_and_grad_bytes,
        optimizer_state_bytes,
        activation_scratch_bytes,
        cce_scratch_bytes,
        cce_saved_logits_bytes,
        peak_vram_bytes,
        packed_tokens_per_micro_batch: packed_s,
        total_steps,
        total_tokens,
        est_seconds_apple_silicon,
        est_seconds_nvidia_t4,
        est_seconds_nvidia_l4,
        recommended_target,
        notes,
    })
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CausalLmFamily;

    fn qwen_1_5b_cfg() -> CausalLmConfig {
        CausalLmConfig {
            family: CausalLmFamily::Qwen2,
            model_type: "qwen2".to_owned(),
            vocab_size: 151_936,
            hidden_size: 1536,
            intermediate_size: 8960,
            num_hidden_layers: 28,
            num_attention_heads: 12,
            num_key_value_heads: 2,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            max_position_embeddings: 32_768,
            tie_word_embeddings: false,
            attention_bias: true,
            has_qk_norm: false,
            query_pre_attn_scalar: None,
            final_logit_softcapping: None,
            layer_specs: Vec::new(),
            bos_token_id: Some(151_643),
            eos_token_ids: vec![151_643],
        }
    }

    #[test]
    fn test_should_match_measured_1_5b_vram_within_ten_percent_and_route_accurately() {
        let cfg = qwen_1_5b_cfg();
        let plan = estimate_training_plan(
            &cfg,
            &TrainPlanRequest {
                mode: TrainPlanMode::Sft,
                quant: BaseQuantMode::Q4 { group_size: 64 },
                rank: 16,
                targets: LoraTarget::all(),
                layer_range: None,
                optim_8bit: true,
                num_examples: 128,
                epochs: 3,
                batch_size: 4,
                micro_batch: 4,
                max_seq_len: 128,
                group_size: 1,
                cartridge_slots: 0,
                router_layers: 0,
                local_vram_budget_bytes: 48 * GIB,
            },
        )
        .expect("plan");

        // Measured DeepSeek-R1-Distill-Qwen-1.5B Q4 base is 1.56 GiB, total ~1.84 GiB!
        let base_gib = plan.base_model_bytes as f64 / GIB as f64;
        assert!(
            (base_gib - 1.56).abs() < 0.15,
            "expected ~1.56 GiB base, got {base_gib:.2} GiB"
        );
        assert_eq!(plan.recommended_target, RecommendedTarget::Local);
        assert_eq!(plan.cce_scratch_bytes, MIB);
        assert!(plan.cce_saved_logits_bytes > 250 * MIB);
        assert_eq!(plan.total_steps, 96);
        let rendered = plan.format_table();
        assert!(rendered.contains("Apple CCE"));
    }

    #[test]
    fn test_should_route_to_kaggle_t4_when_local_budget_is_small() {
        let cfg = qwen_1_5b_cfg();
        let plan = estimate_training_plan(
            &cfg,
            &TrainPlanRequest {
                mode: TrainPlanMode::Sft,
                quant: BaseQuantMode::Q4 { group_size: 64 },
                rank: 16,
                targets: LoraTarget::all(),
                layer_range: None,
                optim_8bit: true,
                num_examples: 64,
                epochs: 2,
                batch_size: 4,
                micro_batch: 4,
                max_seq_len: 256,
                group_size: 1,
                cartridge_slots: 0,
                router_layers: 0,
                local_vram_budget_bytes: GIB, // too small locally -> Kaggle T4!
            },
        )
        .expect("plan");
        assert_eq!(plan.recommended_target, RecommendedTarget::KaggleT4);
    }

    #[test]
    fn test_dynamic_q4_vram_sits_strictly_between_q4_and_q8() {
        let cfg = qwen_1_5b_cfg();
        let req_for = |quant: BaseQuantMode| TrainPlanRequest {
            mode: TrainPlanMode::Sft,
            quant,
            rank: 16,
            targets: LoraTarget::all(),
            layer_range: None,
            optim_8bit: true,
            num_examples: 64,
            epochs: 1,
            batch_size: 4,
            micro_batch: 4,
            max_seq_len: 128,
            group_size: 1,
            cartridge_slots: 0,
            router_layers: 0,
            local_vram_budget_bytes: 48 * GIB,
        };
        let q4 = estimate_training_plan(&cfg, &req_for(BaseQuantMode::Q4 { group_size: 64 }))
            .expect("q4 plan");
        let dq4 =
            estimate_training_plan(&cfg, &req_for(BaseQuantMode::DynamicQ4 { group_size: 64 }))
                .expect("dynamic_q4 plan");
        let q8 = estimate_training_plan(&cfg, &req_for(BaseQuantMode::Q8 { group_size: 64 }))
            .expect("q8 plan");
        let bf16 = estimate_training_plan(&cfg, &req_for(BaseQuantMode::Bf16)).expect("bf16 plan");
        assert!(q4.base_model_bytes < dq4.base_model_bytes);
        assert!(dq4.base_model_bytes < q8.base_model_bytes);
        assert!(q8.base_model_bytes < bf16.base_model_bytes);
    }
}
