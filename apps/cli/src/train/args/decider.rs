//! CLI argument definitions for Gemma 4 Strands Decider training modes.
#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::{Args, Subcommand};

/// Arguments for `tensa train decider` (Gemma 4 Strands Decider classifier training).
#[derive(Debug, Args)]
pub struct TrainDeciderArgs {
    /// Strands Decider training sub-mode (`lora`, `head`, or `rl`).
    #[command(subcommand)]
    pub mode: DeciderTrainMode,
}

/// Supported Gemma 4 Strands Decider training modes.
#[derive(Debug, Subcommand)]
pub enum DeciderTrainMode {
    /// Fine-tune a Gemma 4 Strands Decider checkpoint with BF16 / Q8 / Q4 QLoRA, LoRA+, and
    /// optional 8-bit block-quantized AdamW, exporting a standard HuggingFace PEFT adapter.
    Lora(TrainLoraArgs),
    /// Train a calibrated frozen-backbone residual head (`TempOnly` / `LinearResidual` /
    /// `MlpResidual`) and export a BLAKE3-verified `head.safetensors` bundle.
    Head(TrainHeadArgs),
    /// Run single-process zero-copy GRPO / RLOO / ExactRL post-training for Strands Decider with
    /// exact analytical KL regularization (0 extra reference-model VRAM) and export a PEFT adapter.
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
    /// LoRA adapted modules (`all`, `attn`, `mlp`, or comma-separated `q_proj,v_proj,...`).
    #[arg(long, default_value = "all")]
    pub targets: String,
    /// Optional NEFTune uniform embedding noise magnitude (`0.0` disables; e.g. `5.0` improves
    /// small-dataset generalization with zero extra VRAM).
    #[arg(long, default_value_t = 0.0)]
    pub neftune: f32,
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
    /// Stop early and restore the best validation snapshot after this many non-improving eval
    /// epochs when `--eval-data` is provided (`0` disables early stopping).
    #[arg(long, default_value_t = 2)]
    pub early_stop_patience: usize,
    /// Optional intra-epoch validation interval in optimizer steps (`0` = end-of-epoch only).
    #[arg(long, default_value_t = 0)]
    pub eval_every_steps: usize,
    /// Optional external reward verifier command executed via strict argv per rollout (reads JSON
    /// `{"prompt","completion","answer"}` on stdin and prints a float or `{"reward": f64}`).
    #[arg(long)]
    pub reward_cmd: Option<String>,
    /// Hard wall-clock timeout in milliseconds per `--reward-cmd` invocation.
    #[arg(long, default_value_t = 5000)]
    pub reward_timeout_ms: u64,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Print static VRAM, step-count, and wall-time plan without allocating GPU memory and exit.
    #[arg(long)]
    pub plan: bool,
    /// Print static training plan as JSON and exit.
    #[arg(long)]
    pub plan_json: bool,
}
