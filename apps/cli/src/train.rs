//! Unified zero-PyTorch native GPU training CLI (`tensa train {lora, head, rl}`) backed by
//! `strands-decider` on Apple Metal / NVIDIA CUDA (`clade:RES-233`, P3).
#![forbid(unsafe_code)]

use std::path::PathBuf;
#[cfg(feature = "decide")]
use std::{
    io::{self, Write},
    path::Path,
    sync::Arc,
    time::Instant,
};

use anyhow::Result;
#[cfg(feature = "decide")]
use anyhow::{Context, bail};
use clap::{Args, Subcommand};
#[cfg(feature = "decide")]
use serde::Deserialize;
#[cfg(feature = "decide")]
use strands_decider::{
    AdvantageMode, BaseQuantMode, CriteriaValue, DecideRequest, EvalMetrics, HeadExample,
    HeadTarget, HeadTrainConfig, LoraConfig, LoraExample, LoraTarget, LoraTrainer, OrderedMap,
    QuestionKind, QuestionSpec, RlConfig, RlTrainer, StrandsDeciderModel, compute_metrics,
    fit_head,
};
#[cfg(feature = "decide")]
use tensa_core::Backend;

/// Top-level `tensa train` subcommand arguments.
#[derive(Debug, Args)]
pub struct TrainArgs {
    /// Training mode (`lora`, `head`, or `rl`).
    #[command(subcommand)]
    pub mode: TrainMode,
}

/// Supported native zero-PyTorch training modes.
#[derive(Debug, Subcommand)]
pub enum TrainMode {
    /// Fine-tune a Gemma 4 Strands Decider checkpoint with BF16 / Q8 / Q4 QLoRA, LoRA+, and
    /// optional 8-bit block-quantized AdamW, exporting a standard HuggingFace PEFT adapter.
    Lora(TrainLoraArgs),
    /// Train a calibrated frozen-backbone residual head (`TempOnly` / `LinearResidual` /
    /// `MlpResidual`) and export a BLAKE3-verified `head.safetensors` bundle.
    Head(TrainHeadArgs),
    /// Run single-process zero-copy GRPO / RLOO / ExactRL post-training with exact analytical KL
    /// regularization (0 extra reference-model VRAM) and export a standard PEFT adapter.
    Rl(TrainRlArgs),
}

/// Arguments for `tensa train lora`.
#[derive(Debug, Args)]
pub struct TrainLoraArgs {
    /// Local checkpoint directory or preset (`e2b`, `e4b`, `12b`; defaults to cached `e2b`).
    #[arg(long, default_value = "e2b")]
    pub model: String,
    /// Training dataset JSONL (`{"text": "...", "label": 0}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Labels JSONL (`{"label": 0, "label_text": "..."}` or `{"id": 0, "name": "..."}`).
    #[arg(long)]
    pub labels: PathBuf,
    /// Optional held-out evaluation JSONL (same schema as `--data`).
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Output directory for exported PEFT adapter (`adapter_config.json`,
    /// `adapter_model.safetensors`, `manifest.json`).
    #[arg(long, short)]
    pub out: PathBuf,
    /// Question prompt instruction shown to the decider.
    #[arg(
        long,
        default_value = "Identify the exact category that best matches the input."
    )]
    pub instruction: String,
    /// Frozen base weight quantization (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization group size for `q4` / `q8` (`32` or `64`).
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// Adapted layer scope (`all`, `top20`, or `bottom15`).
    #[arg(long, default_value = "all")]
    pub layers: String,
    /// LoRA rank `r` (`1..=1024`).
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// LoRA alpha scaling (defaults to `2 * rank`).
    #[arg(long)]
    pub alpha: Option<f32>,
    /// LoRA+ B-matrix learning rate multiplier (`1.0` = standard LoRA, `4.0` = LoRA+).
    #[arg(long, default_value_t = 1.0)]
    pub lora_plus: f32,
    /// Use 8-bit block-quantized AdamW (`3.94x` smaller optimizer state).
    #[arg(long)]
    pub optim_8bit: bool,
    /// Number of training epochs.
    #[arg(long, default_value_t = 3)]
    pub epochs: usize,
    /// Effective mini-batch size (examples per optimizer step).
    #[arg(long, default_value_t = 8)]
    pub batch: usize,
    /// Packed GPU micro-batch size per forward/backward command batch.
    #[arg(long, default_value_t = 8)]
    pub micro_batch: usize,
    /// Activation checkpoint threshold (packed tokens; `0` forces full recompute).
    #[arg(long, default_value_t = 1024)]
    pub ckpt_seq: usize,
    /// Peak AdamW learning rate (cosine schedule with 10% linear warmup).
    #[arg(long, default_value_t = 1.5e-4)]
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f32,
    /// Optional cap on number of training examples (useful for smoke runs).
    #[arg(long)]
    pub max_examples: Option<usize>,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Arguments for `tensa train head`.
#[derive(Debug, Args)]
pub struct TrainHeadArgs {
    /// Local checkpoint directory or preset (`e2b`, `e4b`, `12b`; defaults to cached `e2b`).
    #[arg(long, default_value = "e2b")]
    pub model: String,
    /// Training dataset JSONL (`{"text": "...", "label": 0}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Labels JSONL (`{"label": 0, "label_text": "..."}` or `{"id": 0, "name": "..."}`).
    #[arg(long)]
    pub labels: PathBuf,
    /// Optional validation/selection JSONL (when omitted, 20% of `--data` is held out).
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Output directory for `head.safetensors` + `manifest.json`.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Question prompt instruction shown to the decider.
    #[arg(
        long,
        default_value = "Identify the exact category that best matches the input."
    )]
    pub instruction: String,
    /// Frozen base weight quantization (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "bf16")]
    pub quant: String,
    /// Quantization group size for `q4` / `q8`.
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// Optional cap on number of examples.
    #[arg(long)]
    pub max_examples: Option<usize>,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Arguments for `tensa train rl`.
#[derive(Debug, Args)]
pub struct TrainRlArgs {
    /// Local checkpoint directory or preset (`e2b`, `e4b`, `12b`; defaults to cached `e2b`).
    #[arg(long, default_value = "e2b")]
    pub model: String,
    /// Training dataset JSONL (`{"text": "...", "label": 0}` or optional `"rewards": [...]`).
    #[arg(long)]
    pub data: PathBuf,
    /// Labels JSONL (`{"label": 0, "label_text": "..."}` or `{"id": 0, "name": "..."}`).
    #[arg(long)]
    pub labels: PathBuf,
    /// Optional held-out evaluation JSONL.
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Output directory for exported PEFT adapter.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Question prompt instruction shown to the decider.
    #[arg(
        long,
        default_value = "Identify the exact category that best matches the input."
    )]
    pub instruction: String,
    /// RL algorithm (`grpo`, `rloo`, or `exact`).
    #[arg(long, default_value = "rloo")]
    pub algo: String,
    /// Sampled rollouts per prompt `G` for `grpo` / `rloo` (`>= 2`).
    #[arg(long, default_value_t = 8)]
    pub group_size: usize,
    /// Analytical forward-KL regularization coefficient `beta_KL`.
    #[arg(long, default_value_t = 0.05)]
    pub kl_coef: f32,
    /// Policy entropy bonus coefficient.
    #[arg(long, default_value_t = 0.0)]
    pub entropy_coef: f32,
    /// PPO/GRPO update epochs per rollout batch (`>= 1`).
    #[arg(long, default_value_t = 1)]
    pub ppo_epochs: usize,
    /// Frozen base weight quantization (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization group size for `q4` / `q8`.
    #[arg(long, default_value_t = 64)]
    pub group_size_quant: u32,
    /// Adapted layer scope (`all`, `top20`, or `bottom15`).
    #[arg(long, default_value = "all")]
    pub layers: String,
    /// LoRA rank `r` (`1..=1024`).
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// LoRA alpha scaling (defaults to `2 * rank`).
    #[arg(long)]
    pub alpha: Option<f32>,
    /// LoRA+ B-matrix learning rate multiplier.
    #[arg(long, default_value_t = 1.0)]
    pub lora_plus: f32,
    /// Use 8-bit block-quantized AdamW (`3.94x` smaller optimizer state).
    #[arg(long)]
    pub optim_8bit: bool,
    /// Number of RL passes over `--data`.
    #[arg(long, default_value_t = 2)]
    pub epochs: usize,
    /// Mini-batch size (prompts per RL step).
    #[arg(long, default_value_t = 8)]
    pub batch: usize,
    /// Activation checkpoint threshold (packed tokens).
    #[arg(long, default_value_t = 1024)]
    pub ckpt_seq: usize,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 1.0e-4)]
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f32,
    /// Optional cap on number of training examples.
    #[arg(long)]
    pub max_examples: Option<usize>,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Entrypoint for `tensa train`.
#[cfg(not(feature = "decide"))]
pub fn run_train(_args: TrainArgs) -> Result<()> {
    anyhow::bail!(
        "`tensa train` requires the `decide` Cargo feature (rebuild with `--features decide`)"
    )
}

/// Entrypoint for `tensa train`.
#[cfg(feature = "decide")]
pub fn run_train(args: TrainArgs) -> Result<()> {
    match args.mode {
        TrainMode::Lora(a) => run_train_lora(a),
        TrainMode::Head(a) => run_train_head(a),
        TrainMode::Rl(a) => run_train_rl(a),
    }
}

#[cfg(feature = "decide")]
const MAX_DATASET_BYTES: u64 = 128 * 1024 * 1024;
#[cfg(feature = "decide")]
const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
#[cfg(feature = "decide")]
const MIB_F64: f64 = 1024.0 * 1024.0;

#[cfg(feature = "decide")]
#[derive(Debug, Deserialize)]
struct LabelRow {
    #[serde(alias = "id")]
    label: usize,
    #[serde(alias = "name")]
    label_text: String,
    #[serde(default)]
    description: Option<String>,
}

#[cfg(feature = "decide")]
#[derive(Debug, Deserialize)]
struct DataRow {
    text: String,
    label: usize,
    #[serde(default)]
    rewards: Option<Vec<f32>>,
}

#[cfg(feature = "decide")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RlAlgo {
    Grpo,
    Rloo,
    Exact,
}

#[cfg(feature = "decide")]
fn parse_quant_mode(raw: &str, group_size: u32) -> Result<BaseQuantMode> {
    if !matches!(group_size, 32 | 64) {
        bail!("--group-size must be 32 or 64, got {group_size}");
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" => Ok(BaseQuantMode::Bf16),
        "q8" => Ok(BaseQuantMode::Q8 { group_size }),
        "q4" => Ok(BaseQuantMode::Q4 { group_size }),
        other => bail!("invalid --quant `{other}`: expected `bf16`, `q8`, or `q4`"),
    }
}

#[cfg(feature = "decide")]
fn parse_layer_range(
    raw: &str,
    first_shared: usize,
    num_layers: usize,
) -> Result<Option<(usize, usize)>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "all" => Ok(None),
        "top20" | "shared" => Ok(Some((first_shared, num_layers))),
        "bottom15" | "non_shared" => Ok(Some((0, first_shared))),
        other => bail!("invalid --layers `{other}`: expected `all`, `top20`, or `bottom15`"),
    }
}

#[cfg(feature = "decide")]
fn parse_rl_algo(raw: &str) -> Result<RlAlgo> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "grpo" => Ok(RlAlgo::Grpo),
        "rloo" => Ok(RlAlgo::Rloo),
        "exact" => Ok(RlAlgo::Exact),
        other => bail!("invalid --algo `{other}`: expected `grpo`, `rloo`, or `exact`"),
    }
}

#[cfg(feature = "decide")]
#[allow(clippy::disallowed_methods)]
fn read_bounded_text(path: &Path) -> Result<String> {
    let meta =
        std::fs::metadata(path).with_context(|| format!("failed to stat `{}`", path.display()))?;
    if !meta.is_file() {
        bail!("`{}` is not a regular file", path.display());
    }
    if meta.len() > MAX_DATASET_BYTES {
        bail!(
            "`{}` exceeds maximum supported dataset size ({} MiB)",
            path.display(),
            MAX_DATASET_BYTES / (1024 * 1024)
        );
    }
    std::fs::read_to_string(path).with_context(|| format!("failed to read `{}`", path.display()))
}

#[cfg(feature = "decide")]
fn parse_labels_jsonl(text: &str) -> Result<Vec<(String, Option<String>)>> {
    let mut rows: Vec<LabelRow> = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: LabelRow = serde_json::from_str(trimmed)
            .with_context(|| format!("failed to parse label row {}", idx + 1))?;
        rows.push(row);
    }
    rows.sort_by_key(|r| r.label);
    if rows.len() < 2 || rows.len() > 255 {
        bail!(
            "labels JSONL must define between 2 and 255 classes, got {}",
            rows.len()
        );
    }
    for (expected, row) in rows.iter().enumerate() {
        if row.label != expected {
            bail!(
                "label indices must be contiguous 0..{}, found {} at position {expected}",
                rows.len(),
                row.label
            );
        }
    }
    Ok(rows
        .into_iter()
        .map(|r| (r.label_text, r.description))
        .collect())
}

#[cfg(feature = "decide")]
fn load_data_jsonl(path: &Path, num_classes: usize) -> Result<Vec<DataRow>> {
    let text = read_bounded_text(path)?;
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: DataRow = serde_json::from_str(trimmed).with_context(|| {
            format!("failed to parse data row {} in {}", idx + 1, path.display())
        })?;
        if row.label >= num_classes {
            bail!(
                "data row {} has label {} >= num_classes ({num_classes})",
                idx + 1,
                row.label
            );
        }
        if let Some(ref rews) = row.rewards
            && rews.len() != num_classes
        {
            bail!(
                "data row {} has rewards len {} != num_classes ({num_classes})",
                idx + 1,
                rews.len()
            );
        }
        rows.push(row);
    }
    if rows.is_empty() {
        bail!("dataset `{}` contains zero examples", path.display());
    }
    Ok(rows)
}

#[cfg(feature = "decide")]
#[allow(clippy::disallowed_methods)]
fn resolve_decider_model_dir(spec: &str) -> Result<PathBuf> {
    let direct = PathBuf::from(spec);
    if direct.is_dir() && direct.join("config.json").is_file() {
        return Ok(direct);
    }
    let repo_id = match spec.trim().to_ascii_lowercase().as_str() {
        "e2b" | "strands-decider-e2b" => "StrandsAgents/strands-decider-E2B-gemma4-v2-2611",
        "e4b" | "strands-decider-e4b" => "StrandsAgents/strands-decider-E4B-gemma4-v2-2611",
        "12b" | "strands-decider-12b" => "StrandsAgents/strands-decider-12B-gemma4-v2-2611",
        _ => {
            bail!(
                "model `{spec}` is neither a local checkpoint directory nor a known preset \
                 (`e2b`, `e4b`, `12b`)"
            );
        }
    };
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .context("HOME environment variable is unset")?;
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
    let snapshots = hub
        .join(format!("models--{}", repo_id.replace('/', "--")))
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snapshots)
        .with_context(|| {
            format!(
                "cached snapshot not found under `{}`; run `tensa pull strands-decider-e2b` or \
                 pass `--model <LOCAL_DIR>`",
                snapshots.display()
            )
        })?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.join("config.json").is_file()
                && p.join("decision_config.json").is_file()
                && p.join("readout.safetensors").is_file()
        })
        .collect();
    dirs.sort();
    dirs.pop().with_context(|| {
        format!(
            "no complete Strands Decider snapshot in `{}`; run `tensa pull strands-decider-e2b`",
            snapshots.display()
        )
    })
}

#[cfg(feature = "decide")]
fn build_request(
    text: &str,
    instruction: &str,
    labels: &[(String, Option<String>)],
) -> DecideRequest {
    let mut criteria = OrderedMap::new();
    for (name, desc) in labels {
        criteria.push(name.clone(), desc.clone().map(serde_json::Value::String));
    }
    let mut questions = OrderedMap::new();
    questions.push(
        "intent".to_owned(),
        QuestionSpec {
            kind: Some(QuestionKind::Choice),
            instructions: serde_json::Value::String(instruction.to_owned()),
            criteria: Some(CriteriaValue::Map(criteria)),
        },
    );
    DecideRequest {
        model: None,
        state: serde_json::Value::String(text.to_owned()),
        questions,
        images: Vec::new(),
    }
}

#[cfg(feature = "decide")]
fn prompt_digest(instruction: &str, labels: &[(String, Option<String>)]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(instruction.as_bytes());
    for (name, desc) in labels {
        hasher.update(b"\n");
        hasher.update(name.as_bytes());
        if let Some(d) = desc {
            hasher.update(b":");
            hasher.update(d.as_bytes());
        }
    }
    hasher.finalize().to_hex().to_string()
}

#[cfg(feature = "decide")]
fn cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, peak_lr: f32) -> f32 {
    let min_lr = peak_lr * 0.1;
    if step < warmup_steps {
        #[allow(clippy::cast_precision_loss)]
        return peak_lr * ((step + 1) as f32 / warmup_steps.max(1) as f32);
    }
    #[allow(clippy::cast_precision_loss)]
    let progress =
        ((step - warmup_steps) as f64 / (total_steps - warmup_steps).max(1) as f64).clamp(0.0, 1.0);
    let cos = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    #[allow(clippy::cast_possible_truncation)]
    let lr = min_lr + (peak_lr - min_lr) * (cos as f32);
    lr
}

#[cfg(feature = "decide")]
fn shuffle_indices(indices: &mut [usize], seed: u64) {
    let mut state = seed;
    for i in (1..indices.len()).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        #[allow(clippy::cast_possible_truncation)]
        let j = (z as usize) % (i + 1);
        indices.swap(i, j);
    }
}

#[cfg(feature = "decide")]
fn eval_lora_split<B: strands_decider::StrandsDeciderBackend>(
    trainer: &mut LoraTrainer<B>,
    examples: &[LoraExample],
    num_classes: usize,
) -> Result<(EvalMetrics, f64)> {
    let t0 = Instant::now();
    let mut all_probs = Vec::with_capacity(examples.len());
    let mut all_targets = Vec::with_capacity(examples.len());
    for chunk in examples.chunks(8) {
        let refs: Vec<&LoraExample> = chunk.iter().collect();
        let outs = trainer.forward_batch(&refs)?;
        for (ex, out) in chunk.iter().zip(outs) {
            all_probs.push(out.probs);
            all_targets.push(HeadTarget::Class(ex.target));
        }
    }
    let m = compute_metrics(QuestionKind::Choice, num_classes, &all_probs, &all_targets);
    Ok((m, t0.elapsed().as_secs_f64()))
}

#[cfg(feature = "decide")]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_train_lora(args: TrainLoraArgs) -> Result<()> {
    if args.rank == 0 || args.rank > 1024 {
        bail!("--rank must be in 1..=1024, got {}", args.rank);
    }
    if args.epochs == 0 || args.batch == 0 || args.micro_batch == 0 {
        bail!("--epochs, --batch, and --micro-batch must be >= 1");
    }
    if !args.lr.is_finite() || args.lr <= 0.0 {
        bail!("--lr must be finite and > 0, got {}", args.lr);
    }
    if !args.lora_plus.is_finite() || args.lora_plus <= 0.0 {
        bail!("--lora-plus must be finite and > 0, got {}", args.lora_plus);
    }

    let quant_mode = parse_quant_mode(&args.quant, args.group_size)?;
    let labels = parse_labels_jsonl(&read_bounded_text(&args.labels)?)?;
    let num_classes = labels.len();
    let mut train_rows = load_data_jsonl(&args.data, num_classes)?;
    if let Some(cap) = args.max_examples
        && cap > 0
        && cap < train_rows.len()
    {
        train_rows.truncate(cap);
    }
    let eval_rows = match &args.eval_data {
        Some(p) => Some(load_data_jsonl(p, num_classes)?),
        None => None,
    };

    let model_dir = resolve_decider_model_dir(&args.model)?;
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for training")?,
    );
    let mut out = io::stdout().lock();

    let t_load = Instant::now();
    let model = Arc::new(
        StrandsDeciderModel::load_with_quant(Arc::clone(&backend), &model_dir, quant_mode)
            .with_context(|| {
                format!("failed to load decider model from {}", model_dir.display())
            })?,
    );
    let num_layers = model.config().text.num_hidden_layers;
    let first_shared = model.config().text.first_kv_shared_layer();
    let layer_range = parse_layer_range(&args.layers, first_shared, num_layers)?;

    writeln!(
        out,
        "tensa train lora | device={} | model={} | quant={quant_mode:?} | base={:.2} GiB \
         (linear={:.2} GiB) | loaded in {:.2}s",
        backend.device_name(),
        model_dir.display(),
        model.memory_bytes() as f64 / GIB_F64,
        model.linear_memory_bytes() as f64 / GIB_F64,
        t_load.elapsed().as_secs_f64(),
    )?;

    let train_ex: Vec<LoraExample> = train_rows
        .iter()
        .map(|r| {
            let req = build_request(&r.text, &args.instruction, &labels);
            LoraExample::from_request(&model, &req, r.label)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let eval_ex: Option<Vec<LoraExample>> = match eval_rows {
        Some(rows) => Some(
            rows.iter()
                .map(|r| {
                    let req = build_request(&r.text, &args.instruction, &labels);
                    LoraExample::from_request(&model, &req, r.label)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?,
        ),
        None => None,
    };

    let alpha = args.alpha.unwrap_or((args.rank * 2) as f32);
    let lora_cfg = LoraConfig {
        rank: args.rank,
        alpha,
        targets: LoraTarget::all(),
        layer_range,
        seed: args.seed,
        weight_decay: args.weight_decay,
        grad_clip_norm: 1.0,
        checkpoint_threshold_seq: args.ckpt_seq,
        lora_plus_b_lr_ratio: args.lora_plus,
        optimizer_8bit: args.optim_8bit,
        ..LoraConfig::default()
    };
    if !lora_cfg.alpha.is_finite() || lora_cfg.alpha <= 0.0 {
        bail!("--alpha must be finite and > 0, got {}", lora_cfg.alpha);
    }

    let mut trainer = LoraTrainer::new(Arc::clone(&model), lora_cfg)?;
    writeln!(
        out,
        "  examples={} | classes={} | rank={} alpha={} | lora_plus={:.1}x | optim={} | \
         trainable={:.2}M | trainer_mem={:.1} MiB | layers={}",
        train_ex.len(),
        num_classes,
        args.rank,
        alpha,
        args.lora_plus,
        if args.optim_8bit {
            "AdamW-8bit"
        } else {
            "AdamW-FP32"
        },
        trainer.trainable_param_count() as f64 / 1e6,
        trainer.trainer_memory_bytes() as f64 / MIB_F64,
        args.layers,
    )?;

    if let Some(ref evals) = eval_ex {
        let (zs, zs_s) = eval_lora_split(&mut trainer, evals, num_classes)?;
        writeln!(
            out,
            "  zero-shot eval ({} ex, {:.2}s): acc={:.2}% macro_f1={:.2}% nll={:.4} ece={:.4}",
            evals.len(),
            zs_s,
            zs.accuracy * 100.0,
            zs.macro_f1 * 100.0,
            zs.nll,
            zs.ece,
        )?;
    }

    let steps_per_epoch = train_ex.len().div_ceil(args.batch);
    let total_steps = steps_per_epoch * args.epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let mut order: Vec<usize> = (0..train_ex.len()).collect();
    let mut global_step = 0_usize;
    let t_train_start = Instant::now();

    for epoch in 0..args.epochs {
        shuffle_indices(&mut order, args.seed.wrapping_add(epoch as u64 + 1));
        let t_ep = Instant::now();
        let mut ep_loss = 0.0_f64;
        let mut ep_correct = 0_usize;
        let mut ep_tokens = 0_usize;

        for batch_indices in order.chunks(args.batch) {
            trainer.zero_grad()?;
            let inv_b = 1.0_f32 / (batch_indices.len() as f32);
            let mut batch_examples = Vec::with_capacity(batch_indices.len());
            for &idx in batch_indices {
                if let Some(ex) = train_ex.get(idx) {
                    batch_examples.push(ex);
                }
            }
            for mb in batch_examples.chunks(args.micro_batch) {
                let weights = vec![inv_b; mb.len()];
                let stats_vec = trainer.forward_backward_batch(mb, &weights)?;
                for (ex, st) in mb.iter().zip(stats_vec) {
                    ep_loss += f64::from(-st.logprob);
                    if st.correct {
                        ep_correct += 1;
                    }
                    ep_tokens += ex.seq_len();
                }
            }
            let lr = cosine_lr(global_step, total_steps, warmup_steps, args.lr);
            let opt = trainer.optim_step(lr)?;
            global_step += 1;

            if global_step == 1 || global_step.is_multiple_of(10) || global_step == total_steps {
                let elapsed = t_ep.elapsed().as_secs_f64().max(1e-6);
                let seen = (global_step - epoch * steps_per_epoch)
                    .saturating_mul(args.batch)
                    .min(train_ex.len())
                    .max(1);
                writeln!(
                    out,
                    "  [epoch {}/{} step {global_step}/{total_steps}] lr={:.2e} loss={:.4} \
                     acc={:.1}% gnorm={:.3} | {:.1} ms/ex | {:.0} tok/s | gpu={:.2} GiB",
                    epoch + 1,
                    args.epochs,
                    opt.lr,
                    ep_loss / (seen as f64),
                    (ep_correct as f64 / seen as f64) * 100.0,
                    opt.grad_norm,
                    (elapsed * 1000.0) / (seen as f64),
                    ep_tokens as f64 / elapsed,
                    backend.current_allocated_bytes() as f64 / GIB_F64,
                )?;
                out.flush()?;
            }
        }

        let ep_s = t_ep.elapsed().as_secs_f64().max(1e-6);
        writeln!(
            out,
            "  epoch {}/{} done in {:.2}s | train_loss={:.4} train_acc={:.2}% | {:.1} ms/ex | \
             {:.0} tok/s",
            epoch + 1,
            args.epochs,
            ep_s,
            ep_loss / (train_ex.len() as f64),
            (ep_correct as f64 / train_ex.len() as f64) * 100.0,
            (ep_s * 1000.0) / (train_ex.len() as f64),
            ep_tokens as f64 / ep_s,
        )?;
    }

    if let Some(ref evals) = eval_ex {
        let (ev, ev_s) = eval_lora_split(&mut trainer, evals, num_classes)?;
        writeln!(
            out,
            "  final eval ({} ex, {:.2}s): acc={:.2}% macro_f1={:.2}% nll={:.4} brier={:.4} \
             ece={:.4}",
            evals.len(),
            ev_s,
            ev.accuracy * 100.0,
            ev.macro_f1 * 100.0,
            ev.nll,
            ev.brier,
            ev.ece,
        )?;
    }

    let digest = prompt_digest(&args.instruction, &labels);
    trainer.export_peft(&args.out, &digest)?;
    writeln!(
        out,
        "\nExported standard PEFT LoRA adapter to `{}` in {:.2}s total.",
        args.out.display(),
        t_train_start.elapsed().as_secs_f64(),
    )?;
    writeln!(
        out,
        "Serve with zero LoRA latency overhead:\n  tensa serve --decider-adapter my-adapter={}",
        args.out.display(),
    )?;
    Ok(())
}

#[cfg(feature = "decide")]
#[allow(clippy::cast_precision_loss)]
fn run_train_head(args: TrainHeadArgs) -> Result<()> {
    let quant_mode = parse_quant_mode(&args.quant, args.group_size)?;
    let labels = parse_labels_jsonl(&read_bounded_text(&args.labels)?)?;
    let num_classes = labels.len();
    let mut rows = load_data_jsonl(&args.data, num_classes)?;
    if let Some(cap) = args.max_examples
        && cap > 0
        && cap < rows.len()
    {
        rows.truncate(cap);
    }
    let eval_rows = match &args.eval_data {
        Some(p) => Some(load_data_jsonl(p, num_classes)?),
        None => None,
    };

    let model_dir = resolve_decider_model_dir(&args.model)?;
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for training")?,
    );
    let mut out = io::stdout().lock();

    let t0 = Instant::now();
    let model = StrandsDeciderModel::load_with_quant(Arc::clone(&backend), &model_dir, quant_mode)?;
    writeln!(
        out,
        "tensa train head | device={} | model={} | quant={quant_mode:?} | loaded in {:.2}s",
        backend.device_name(),
        model_dir.display(),
        t0.elapsed().as_secs_f64(),
    )?;

    let extract = |items: &[DataRow]| -> Result<Vec<HeadExample>> {
        let mut out_ex = Vec::with_capacity(items.len());
        for row in items {
            let req = build_request(&row.text, &args.instruction, &labels);
            let mut feats = model.extract_features(&req)?;
            let qf = feats
                .pop()
                .context("extract_features returned empty feature vector")?;
            out_ex.push(HeadExample {
                hidden: qf.hidden,
                capped_logits: qf.capped_logits,
                target: HeadTarget::Class(row.label),
            });
        }
        Ok(out_ex)
    };

    let t_feat = Instant::now();
    let all_ex = extract(&rows)?;
    let (train_ex, select_ex) = match eval_rows {
        Some(ev) => (all_ex, extract(&ev)?),
        None => {
            if all_ex.len() < 4 {
                bail!(
                    "need at least 4 examples when --eval-data is omitted (got {})",
                    all_ex.len()
                );
            }
            let split = (all_ex.len() * 4) / 5;
            let mut tr = all_ex;
            let sel = tr.split_off(split);
            (tr, sel)
        }
    };
    writeln!(
        out,
        "  extracted features in {:.2}s | train={} select={}",
        t_feat.elapsed().as_secs_f64(),
        train_ex.len(),
        select_ex.len(),
    )?;

    let option_names: Vec<String> = labels.iter().map(|(n, _)| n.clone()).collect();
    let mut cfg = HeadTrainConfig::default_for(
        QuestionKind::Choice,
        option_names,
        model.config().decision.temperature,
    );
    cfg.seed = args.seed;

    let (trained, report) = fit_head("intent", &train_ex, Some(&select_ex), &cfg)?;
    let final_sel = trained.evaluate(&select_ex)?;
    trained.save_bundle(&args.out)?;

    writeln!(
        out,
        "  selected={:?} | zero_shot_loss={:.4} -> trained_nll={:.4} | acc={:.2}% macro_f1={:.2}% \
         ece={:.4}",
        report.best_arch,
        report.zero_shot_select_loss.unwrap_or(f64::NAN),
        final_sel.nll,
        final_sel.accuracy * 100.0,
        final_sel.macro_f1 * 100.0,
        final_sel.ece,
    )?;
    writeln!(
        out,
        "Saved calibrated head bundle to `{}`.",
        args.out.display()
    )?;
    Ok(())
}

#[cfg(feature = "decide")]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_train_rl(args: TrainRlArgs) -> Result<()> {
    if args.rank == 0 || args.rank > 1024 {
        bail!("--rank must be in 1..=1024, got {}", args.rank);
    }
    if args.epochs == 0 || args.batch == 0 || args.ppo_epochs == 0 {
        bail!("--epochs, --batch, and --ppo-epochs must be >= 1");
    }
    let algo = parse_rl_algo(&args.algo)?;
    let quant_mode = parse_quant_mode(&args.quant, args.group_size_quant)?;
    let labels = parse_labels_jsonl(&read_bounded_text(&args.labels)?)?;
    let num_classes = labels.len();
    let mut train_rows = load_data_jsonl(&args.data, num_classes)?;
    if let Some(cap) = args.max_examples
        && cap > 0
        && cap < train_rows.len()
    {
        train_rows.truncate(cap);
    }
    let eval_rows = match &args.eval_data {
        Some(p) => Some(load_data_jsonl(p, num_classes)?),
        None => None,
    };

    let model_dir = resolve_decider_model_dir(&args.model)?;
    let backend =
        Arc::new(tensa::DefaultBackend::open().context("failed to initialize GPU backend for RL")?);
    let mut out = io::stdout().lock();

    let model = Arc::new(StrandsDeciderModel::load_with_quant(
        Arc::clone(&backend),
        &model_dir,
        quant_mode,
    )?);
    let num_layers = model.config().text.num_hidden_layers;
    let first_shared = model.config().text.first_kv_shared_layer();
    let layer_range = parse_layer_range(&args.layers, first_shared, num_layers)?;

    let train_ex: Vec<LoraExample> = train_rows
        .iter()
        .map(|r| {
            let req = build_request(&r.text, &args.instruction, &labels);
            LoraExample::from_request(&model, &req, r.label)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let eval_ex: Option<Vec<LoraExample>> = match eval_rows {
        Some(rows) => Some(
            rows.iter()
                .map(|r| {
                    let req = build_request(&r.text, &args.instruction, &labels);
                    LoraExample::from_request(&model, &req, r.label)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?,
        ),
        None => None,
    };

    let alpha = args.alpha.unwrap_or((args.rank * 2) as f32);
    let lora_cfg = LoraConfig {
        rank: args.rank,
        alpha,
        targets: LoraTarget::all(),
        layer_range,
        seed: args.seed,
        weight_decay: args.weight_decay,
        grad_clip_norm: 1.0,
        checkpoint_threshold_seq: args.ckpt_seq,
        lora_plus_b_lr_ratio: args.lora_plus,
        optimizer_8bit: args.optim_8bit,
        ..LoraConfig::default()
    };
    let lora_trainer = LoraTrainer::new(Arc::clone(&model), lora_cfg)?;
    let advantage_mode = match algo {
        RlAlgo::Grpo => AdvantageMode::GrpoNormalized,
        RlAlgo::Rloo | RlAlgo::Exact => AdvantageMode::Rloo,
    };
    let rl_cfg = RlConfig {
        group_size: args.group_size,
        kl_coef: args.kl_coef,
        entropy_coef: args.entropy_coef,
        ppo_epochs: args.ppo_epochs,
        advantage_mode,
        seed: args.seed,
        ..RlConfig::default()
    };
    let mut rl = RlTrainer::new(lora_trainer, rl_cfg)?;

    writeln!(
        out,
        "tensa train rl | device={} | algo={algo:?} | G={} kl={:.3} | quant={quant_mode:?} | \
         optim={} | examples={}",
        backend.device_name(),
        args.group_size,
        args.kl_coef,
        if args.optim_8bit {
            "AdamW-8bit"
        } else {
            "AdamW-FP32"
        },
        train_ex.len(),
    )?;

    let t_ref = Instant::now();
    let ref_logprobs = rl.precompute_ref_logprobs(&train_ex)?;
    writeln!(
        out,
        "  precomputed zero-copy reference log-probs ({} ex) in {:.2}s",
        ref_logprobs.len(),
        t_ref.elapsed().as_secs_f64(),
    )?;

    let steps_per_epoch = train_ex.len().div_ceil(args.batch);
    let total_steps = steps_per_epoch * args.epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let mut order: Vec<usize> = (0..train_ex.len()).collect();
    let mut global_step = 0_usize;
    let t_start = Instant::now();

    for epoch in 0..args.epochs {
        shuffle_indices(&mut order, args.seed.wrapping_add(epoch as u64 + 1));
        for batch_indices in order.chunks(args.batch) {
            let mut batch_ex = Vec::with_capacity(batch_indices.len());
            let mut batch_refs = Vec::with_capacity(batch_indices.len());
            for &idx in batch_indices {
                if let (Some(ex), Some(r)) = (train_ex.get(idx), ref_logprobs.get(idx)) {
                    batch_ex.push(ex);
                    batch_refs.push(r.as_slice());
                }
            }
            let lr = cosine_lr(global_step, total_steps, warmup_steps, args.lr);
            let stats = match algo {
                RlAlgo::Exact => {
                    rl.step_batch_exact(&batch_ex, Some(&batch_refs), lr, |bi, v_opts| {
                        let row_idx = batch_indices.get(bi).copied().unwrap_or(0);
                        if let Some(row) = train_rows.get(row_idx) {
                            if let Some(ref custom) = row.rewards {
                                return custom.clone();
                            }
                            let mut rews = vec![0.0_f32; v_opts];
                            if let Some(slot) = rews.get_mut(row.label) {
                                *slot = 1.0;
                            }
                            return rews;
                        }
                        vec![0.0_f32; v_opts]
                    })?
                }
                RlAlgo::Grpo | RlAlgo::Rloo => {
                    rl.step_batch(&batch_ex, Some(&batch_refs), lr, |bi, action| {
                        let row_idx = batch_indices.get(bi).copied().unwrap_or(0);
                        if let Some(row) = train_rows.get(row_idx) {
                            if let Some(ref custom) = row.rewards {
                                return custom.get(action).copied().unwrap_or(0.0);
                            }
                            return if action == row.label { 1.0 } else { 0.0 };
                        }
                        0.0
                    })?
                }
            };
            global_step += 1;
            if global_step == 1 || global_step.is_multiple_of(5) || global_step == total_steps {
                writeln!(
                    out,
                    "  [epoch {}/{} step {global_step}/{total_steps}] lr={:.2e} reward={:.3} \
                     loss={:.4} kl={:.4} ent={:.3} clip={:.1}% gnorm={:.3}",
                    epoch + 1,
                    args.epochs,
                    stats.optim.lr,
                    stats.mean_reward,
                    stats.mean_loss,
                    stats.mean_kl,
                    stats.mean_entropy,
                    stats.clip_fraction * 100.0,
                    stats.optim.grad_norm,
                )?;
                out.flush()?;
            }
        }
    }

    if let Some(ref evals) = eval_ex {
        let (ev, ev_s) = eval_lora_split(rl.trainer_mut(), evals, num_classes)?;
        writeln!(
            out,
            "  final eval ({} ex, {:.2}s): acc={:.2}% macro_f1={:.2}% nll={:.4} ece={:.4}",
            evals.len(),
            ev_s,
            ev.accuracy * 100.0,
            ev.macro_f1 * 100.0,
            ev.nll,
            ev.ece,
        )?;
    }

    let digest = prompt_digest(&args.instruction, &labels);
    rl.trainer().export_peft(&args.out, &digest)?;
    writeln!(
        out,
        "\nExported RL-trained PEFT adapter to `{}` in {:.2}s total.",
        args.out.display(),
        t_start.elapsed().as_secs_f64(),
    )?;
    Ok(())
}

#[cfg(all(test, feature = "decide"))]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_quant_layers_and_rl_algo_modes() {
        assert_eq!(
            parse_quant_mode("bf16", 64).expect("bf16"),
            BaseQuantMode::Bf16
        );
        assert_eq!(
            parse_quant_mode("Q8", 32).expect("q8"),
            BaseQuantMode::Q8 { group_size: 32 }
        );
        assert_eq!(
            parse_quant_mode("q4", 64).expect("q4"),
            BaseQuantMode::Q4 { group_size: 64 }
        );
        assert!(parse_quant_mode("fp4", 64).is_err());
        assert!(parse_quant_mode("q4", 128).is_err());

        assert_eq!(parse_layer_range("all", 15, 35).expect("all"), None);
        assert_eq!(
            parse_layer_range("top20", 15, 35).expect("top20"),
            Some((15, 35))
        );
        assert_eq!(
            parse_layer_range("bottom15", 15, 35).expect("bottom15"),
            Some((0, 15))
        );
        assert!(parse_layer_range("middle", 15, 35).is_err());

        assert_eq!(parse_rl_algo("grpo").expect("grpo"), RlAlgo::Grpo);
        assert_eq!(parse_rl_algo("RLOO").expect("rloo"), RlAlgo::Rloo);
        assert_eq!(parse_rl_algo("exact").expect("exact"), RlAlgo::Exact);
        assert!(parse_rl_algo("ppo").is_err());
    }

    #[test]
    fn test_should_parse_both_label_jsonl_schemas() {
        let b77 = "{\"label\": 1, \"label_text\": \"card_arrival\"}\n{\"label\": 0, \
                   \"label_text\": \"activate_my_card\"}\n";
        let parsed = parse_labels_jsonl(b77).expect("parse b77");
        assert_eq!(
            parsed,
            vec![
                ("activate_my_card".to_owned(), None),
                ("card_arrival".to_owned(), None),
            ]
        );

        let custom = "{\"id\": 0, \"name\": \"urgent\", \"description\": \"Needs reply \
                      now\"}\n{\"id\": 1, \"name\": \"normal\"}\n";
        let parsed2 = parse_labels_jsonl(custom).expect("parse custom");
        assert_eq!(
            parsed2,
            vec![
                ("urgent".to_owned(), Some("Needs reply now".to_owned())),
                ("normal".to_owned(), None),
            ]
        );

        // Non-contiguous IDs must be rejected
        let bad = "{\"label\": 0, \"label_text\": \"a\"}\n{\"label\": 2, \"label_text\": \"b\"}\n";
        assert!(parse_labels_jsonl(bad).is_err());
    }

    #[test]
    fn test_should_compute_bounded_cosine_lr_schedule() {
        let peak = 2e-4_f32;
        let lr0 = cosine_lr(0, 100, 10, peak);
        let lr9 = cosine_lr(9, 100, 10, peak);
        let lr50 = cosine_lr(50, 100, 10, peak);
        let lr100 = cosine_lr(100, 100, 10, peak);
        assert!((lr0 - peak * 0.1).abs() < 1e-7);
        assert!((lr9 - peak).abs() < 1e-7);
        assert!(lr50 < peak && lr50 > peak * 0.1);
        assert!((lr100 - peak * 0.1).abs() < 1e-7);
    }
}
