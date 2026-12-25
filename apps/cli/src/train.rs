//! Unified zero-PyTorch native GPU training CLI (`tensa train {lora, head, rl, sft, dpo, grpo}`)
//! backed by `strands-decider` and `tensa-lm-train` on Apple Metal / NVIDIA CUDA (`clade:RES-233`,
//! P3 + Stage A).
#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

use anyhow::{Context, Result, bail};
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
use tensa_core::Backend;
use tensa_lm_train::{
    AdvantageMode as LmAdvantageMode, BaseQuantMode as LmQuantMode, CartridgeConfig,
    CartridgeTrainer, CausalExample, CausalLmConfig, CausalLmInferenceEngine, CausalLmModel,
    CausalLoraConfig, CausalLoraTrainer, ChatMessage, ChatTemplate, DetectedDatasetKind,
    EvalCandidateSpec, EvalSuiteReport, ExternalRewardVerifier, GenerativeGrpoConfig,
    GenerativeGrpoTrainer, JudgePairOutcome, LoraTarget as LmLoraTarget, MetricRecord,
    MetricsWriter, ModelCardSpec, ModelRouter, ModelRouterConfig, RewardVerifier,
    RlCollapseMonitor, RouterSpec, SamplingParams, SftDataset, SftJobConfig, SplitMix64,
    SweepReport, SweepTrialOutcome, TrainJobEvent, TrainPlanMode, TrainPlanRequest,
    TrainRecipeConfig, aggregate_judge_verdict, build_judge_prompt, clean_sft_dataset_to_jsonl,
    compute_tokenizer_fingerprint, count_jsonl_examples, default_tok_cache_dir,
    derive_auto_sft_config, detect_dataset_kind, dpo_step_batch_with_ref,
    estimate_auto_max_seq_len, estimate_training_plan, eval_dpo_dataset_with_ref,
    extract_truncated_hidden, inspect_sft_dataset_with_eval_from_model_dir, load_dpo_dataset,
    load_grpo_dataset, load_or_build_tokenized_dataset, load_router_jsonl,
    load_sft_jsonl_with_template, merge_peft_to_safetensors, pack_indices_by_token_budget,
    pack_sft_dataset_from_model_dir, parse_judge_response, read_peft_adapter_metadata,
    run_eval_suite_with_baseline, run_sft_job_dataset, run_with_oom_backoff,
    summarize_judge_outcomes, write_model_card,
};

use crate::{
    hf_hub_io::{PushHubOptions, push_to_hf_hub_blocking, require_hf_token, resolve_dataset_input},
    hub::DEFAULT_HF_ENDPOINT,
    train_ops::{TrainRunGuard, TrainRunStore, probe_local_vram_budget_bytes},
};

/// Top-level `tensa train` subcommand arguments.
#[derive(Debug, Args)]
pub struct TrainArgs {
    /// Training mode (`sft`, `dpo`, `grpo`, `asr`, `router`, `cartridge`, `merge`, `runs`,
    /// `decider`).
    #[command(subcommand)]
    pub mode: TrainMode,
}

/// Supported native zero-PyTorch single-GPU training modes.
#[derive(Debug, Subcommand)]
pub enum TrainMode {
    /// [Start Here] Zero-config smart training: auto-detects data format (SFT/DPO/GRPO/ASR/Docs),
    /// pulls models & HF datasets, picks single-GPU defaults, splits validation, and prints
    /// Before vs After results.
    Auto(TrainAutoArgs),
    /// [Recipe] Run a Git-versioned YAML/JSON training recipe (`tensa train run --config
    /// train.yaml`).
    Run(TrainRunConfigArgs),
    /// [Sweep] Single-GPU hyperparameter grid search from `sweep:` in `train.yaml` — loads the
    /// frozen base model and `mmap` token cache ONCE across all trials and ranks winners by
    /// validation NLL.
    Sweep(TrainSweepArgs),
    /// [Recipe] Generate a documented starter `train.yaml` experiment file.
    Init(TrainInitArgs),
    /// [Supervised / SFT] Teach the model exact outputs or style from prompt/completion or chat
    /// examples (Q4/Q8 QLoRA, 1 MiB Apple CCE, 8-bit AdamW, early stopping, atomic `--resume`).
    Sft(TrainSftArgs),
    /// [Preference / DPO] Align the model using `(prompt, chosen, rejected)` preference pairs with
    /// zero extra reference-model VRAM.
    Dpo(TrainDpoArgs),
    /// [Rule-Verified RL] Optimize reasoning/format via GRPO/RLOO whenever an automatic rule
    /// (`exact`, `json`, `regex`, `exit-code`, `cmd`) can score completions.
    Grpo(TrainGrpoArgs),
    /// [Speech ASR] Fine-tune Cohere Transcribe 2.0 ASR domain vocabulary (~544 KiB LoRA, 0 ms
    /// runtime overhead when fused).
    Asr(TrainAsrArgs),
    /// [Neural TTS] Train Tier-C pure-neural edge TTS (VocosMini ConvNeXt + AcousticMini
    /// BiTransformer + MPD/MRD GAN) natively on GPU with zero PyTorch.
    Tts(TrainTtsArgs),
    /// [Routing] Train a fast truncated-depth Model Router (`argmax_m (p_m(x) - lambda * c_m)`).
    Router(TrainRouterArgs),
    /// [Docs Injection] Compress a documents folder into a `< 2 MiB` soft-prefix Context
    /// Cartridge on a frozen base model.
    Cartridge(TrainCartridgeArgs),
    /// [Deploy] Merge a trained PEFT LoRA adapter offline into a standalone HuggingFace model
    /// directory (zero GPU VRAM).
    Merge(TrainMergeArgs),
    /// [History] List local training runs stored in SQLite (`train_runs.db`).
    Runs(TrainRunsArgs),
    /// [Classifier] Gemma 4 Strands Decider training (`lora`, `head`, `rl`).
    Decider(TrainDeciderArgs),
}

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

/// Arguments for `tensa train sft` (general dense Causal LM supervised fine-tuning).
#[derive(Debug, Args)]
pub struct TrainSftArgs {
    /// Local HF checkpoint directory or cached preset (`deepseek-r1-1.5b`, `qwen2.5-0.5b`,
    /// `qwen3-0.6b`, `qwen3-1.7b`).
    #[arg(long)]
    pub model: String,
    /// SFT JSONL (`{"messages": [...]}` or `{"prompt": "...", "completion": "..."}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Optional held-out evaluation JSONL.
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Output directory for exported HuggingFace PEFT adapter.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Optional directory for atomic full-state checkpoints (`save_state`).
    #[arg(long)]
    pub checkpoint_dir: Option<PathBuf>,
    /// Save a full resumable state checkpoint every `N` optimizer steps (`0` = only at end).
    #[arg(long, default_value_t = 0)]
    pub save_every: u64,
    /// Optional path to an existing `save_state` checkpoint directory to resume from.
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// Optional existing PEFT LoRA adapter directory to warm-start LoRA weights from (multi-stage
    /// training continuation without offline weight merge).
    #[arg(long)]
    pub init_adapter: Option<PathBuf>,
    /// Frozen base quantization (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// LoRA rank `r` (`1..=1024`).
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// LoRA alpha (defaults to `2 * rank`).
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
    /// Number of training epochs.
    #[arg(long, default_value_t = 1)]
    pub epochs: usize,
    /// Effective mini-batch size (examples per optimizer step).
    #[arg(long, default_value_t = 4)]
    pub batch: usize,
    /// Packed varlen GPU micro-batch size per forward/backward command batch (automatically backs
    /// off on GPU OOM).
    #[arg(long, default_value_t = 4)]
    pub micro_batch: usize,
    /// Optional token budget per packed varlen micro-batch (e.g., `2048` or `4096`). When `> 0`,
    /// uses Best-Fit Decreasing bin packing to bound peak activation VRAM for long sequences.
    #[arg(long, default_value_t = 0)]
    pub pack_tokens: usize,
    /// Maximum sequence length in tokens.
    #[arg(long, default_value_t = 512)]
    pub max_seq_len: usize,
    /// Skip the model's `chat_template` for `prompt`/`completion` rows (use raw base-model text
    /// continuation instead of Instruct chat role formatting).
    #[arg(long)]
    pub raw_prompt: bool,
    /// Optional system prompt prepended consistently to every example without an explicit
    /// `system` turn (persisted in `manifest.json` for `tensa chat --adapter` and `tensa eval`).
    #[arg(long)]
    pub system: Option<String>,
    /// Peak AdamW learning rate (cosine schedule with 10% warmup).
    #[arg(long, default_value_t = 2.0e-4)]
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

/// Arguments for `tensa train dpo` (zero-copy Causal LM Direct Preference Optimization).
#[derive(Debug, Args)]
pub struct TrainDpoArgs {
    /// Local HF checkpoint directory or cached preset.
    #[arg(long)]
    pub model: String,
    /// DPO preference JSONL (`{"prompt": "...", "chosen": "...", "rejected": "..."}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Optional held-out DPO evaluation dataset (auto 90/10 split when omitted and >= 10 pairs).
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Output directory for exported HuggingFace PEFT adapter.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Optional directory for atomic full-state checkpoints.
    #[arg(long)]
    pub checkpoint_dir: Option<PathBuf>,
    /// Optional path to a `save_state` checkpoint directory to resume from.
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// Optional existing PEFT LoRA adapter directory to warm-start from (e.g., SFT -> DPO).
    #[arg(long)]
    pub init_adapter: Option<PathBuf>,
    /// Optional system prompt prepended consistently across preference pairs.
    #[arg(long)]
    pub system: Option<String>,
    /// DPO inverse temperature `beta`.
    #[arg(long, default_value_t = 0.1)]
    pub beta: f32,
    /// Frozen base quantization (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// LoRA rank `r`.
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// LoRA alpha (defaults to `2 * rank`).
    #[arg(long)]
    pub alpha: Option<f32>,
    /// LoRA+ B-matrix learning rate multiplier.
    #[arg(long, default_value_t = 1.0)]
    pub lora_plus: f32,
    /// LoRA adapted modules (`all`, `attn`, `mlp`, or comma-separated names).
    #[arg(long, default_value = "all")]
    pub targets: String,
    /// Consecutive non-improving validation epochs before early stopping (`0` disables).
    #[arg(long, default_value_t = 2)]
    pub early_stop_patience: usize,
    /// Use 8-bit block-quantized AdamW.
    #[arg(long)]
    pub optim_8bit: bool,
    /// Number of training epochs.
    #[arg(long, default_value_t = 1)]
    pub epochs: usize,
    /// Preference pairs per optimizer step.
    #[arg(long, default_value_t = 2)]
    pub batch: usize,
    /// Maximum sequence length per response.
    #[arg(long, default_value_t = 512)]
    pub max_seq_len: usize,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 1.0e-4)]
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f32,
    /// Optional cap on number of pairs.
    #[arg(long)]
    pub max_examples: Option<usize>,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Print static VRAM/step/time plan without allocating GPU memory and exit.
    #[arg(long)]
    pub plan: bool,
    /// Print static plan as JSON and exit.
    #[arg(long)]
    pub plan_json: bool,
}

/// Arguments for `tensa train grpo` (single-process zero-copy generative Causal LM GRPO/RLOO).
#[derive(Debug, Args)]
pub struct TrainGrpoArgs {
    /// Local HF checkpoint directory or cached preset.
    #[arg(long)]
    pub model: String,
    /// GRPO prompt/answer JSONL (`{"prompt": "...", "answer": "..."}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Optional held-out GRPO evaluation prompts (auto 90/10 split when omitted and >= 10
    /// prompts).
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Output directory for exported HuggingFace PEFT adapter.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Optional directory for atomic full-state checkpoints.
    #[arg(long)]
    pub checkpoint_dir: Option<PathBuf>,
    /// Optional path to a `save_state` checkpoint directory to resume from.
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// Optional existing PEFT LoRA adapter directory to warm-start from (e.g., SFT -> GRPO).
    #[arg(long)]
    pub init_adapter: Option<PathBuf>,
    /// Optional system prompt prepended consistently across GRPO prompts.
    #[arg(long)]
    pub system: Option<String>,
    /// Advantage mode (`grpo`, `rloo`, or `dr_grpo`).
    #[arg(long, default_value = "rloo")]
    pub algo: String,
    /// Sampled completions per prompt (`G >= 2`).
    #[arg(long, default_value_t = 4)]
    pub group_size: usize,
    /// Maximum newly generated tokens per rollout.
    #[arg(long, default_value_t = 64)]
    pub max_new_tokens: usize,
    /// Sampling temperature (`1.0` = unwarped policy).
    #[arg(long, default_value_t = 1.0)]
    pub temperature: f32,
    /// Optional top-k truncation (`0` disables top-k).
    #[arg(long, default_value_t = 0)]
    pub top_k: usize,
    /// Nucleus top-p cutoff (`1.0` disables top-p).
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f32,
    /// Schulman k3 KL penalty coefficient `beta_KL`.
    #[arg(long, default_value_t = 0.04)]
    pub kl_coef: f32,
    /// PPO epochs per collected rollout batch.
    #[arg(long, default_value_t = 1)]
    pub ppo_epochs: usize,
    /// Frozen base quantization (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub group_size_quant: u32,
    /// LoRA rank `r`.
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// LoRA alpha (defaults to `2 * rank`).
    #[arg(long)]
    pub alpha: Option<f32>,
    /// LoRA+ B-matrix learning rate multiplier.
    #[arg(long, default_value_t = 1.0)]
    pub lora_plus: f32,
    /// LoRA adapted modules (`all`, `attn`, `mlp`, or comma-separated names).
    #[arg(long, default_value = "all")]
    pub targets: String,
    /// Consecutive non-improving validation epochs before early stopping (`0` disables).
    #[arg(long, default_value_t = 2)]
    pub early_stop_patience: usize,
    /// Use 8-bit block-quantized AdamW.
    #[arg(long)]
    pub optim_8bit: bool,
    /// Number of passes over `--data`.
    #[arg(long, default_value_t = 1)]
    pub epochs: usize,
    /// Prompts per GRPO step.
    #[arg(long, default_value_t = 2)]
    pub batch: usize,
    /// Maximum prompt length in tokens.
    #[arg(long, default_value_t = 256)]
    pub max_prompt_len: usize,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 5.0e-5)]
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f32,
    /// Optional cap on number of prompts.
    #[arg(long)]
    pub max_examples: Option<usize>,
    /// Built-in zero-code reward verifier (`exact`, `contains`, `regex:<pat>`, `json`,
    /// `json-keys:<k1,k2>`, `json-schema:<path>`, `exit-code:<cmd>`, `cmd:<cmd>`).
    #[arg(long)]
    pub reward: Option<String>,
    /// Optional external reward verifier command executed via strict argv per rollout (reads JSON
    /// `{"prompt","completion","answer"}` on stdin and prints a float or `{"reward": f64}`).
    #[arg(long)]
    pub reward_cmd: Option<String>,
    /// Hard wall-clock timeout in milliseconds per subprocess reward invocation.
    #[arg(long, default_value_t = 5000)]
    pub reward_timeout_ms: u64,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Print static VRAM/step/time plan without allocating GPU memory and exit.
    #[arg(long)]
    pub plan: bool,
    /// Print static plan as JSON and exit.
    #[arg(long)]
    pub plan_json: bool,
}

/// Arguments for `tensa train router` (truncated-depth calibrated Model Router).
#[derive(Debug, Args)]
pub struct TrainRouterArgs {
    /// Local HF checkpoint directory or cached preset used as the frozen feature extractor.
    #[arg(long)]
    pub model: String,
    /// Training JSONL (`{"prompt": "...", "scores": [0.9, 0.2, ...]}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Optional validation/calibration JSONL.
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Candidate model specs formatted as `name=cost` (repeatable, at least 2 models).
    #[arg(long = "candidate", required = true)]
    pub candidates: Vec<String>,
    /// Output directory for `router.safetensors` + `router_config.json`.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Number of initial transformer layers to run (`0` defaults to `num_layers / 2`).
    #[arg(long, default_value_t = 0)]
    pub truncate_layers: usize,
    /// MLP hidden width (`0` = linear calibrated head).
    #[arg(long, default_value_t = 128)]
    pub mlp_hidden: usize,
    /// Cost-tradeoff coefficient `lambda` evaluated in the final summary.
    #[arg(long, default_value_t = 0.2)]
    pub lambda: f32,
    /// Frozen base quantization (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// Maximum prompt length in tokens.
    #[arg(long, default_value_t = 256)]
    pub max_seq_len: usize,
    /// AdamW head fitting epochs.
    #[arg(long, default_value_t = 200)]
    pub epochs: usize,
    /// AdamW learning rate.
    #[arg(long, default_value_t = 5.0e-3)]
    pub lr: f32,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Print static plan without allocating GPU memory and exit.
    #[arg(long)]
    pub plan: bool,
    /// Print static plan as JSON and exit.
    #[arg(long)]
    pub plan_json: bool,
}

/// Arguments for `tensa train cartridge` (K-slot soft-prefix Context Cartridge).
#[derive(Debug, Args)]
pub struct TrainCartridgeArgs {
    /// Local HF checkpoint directory or cached preset (frozen during cartridge optimization).
    #[arg(long)]
    pub model: String,
    /// QA / distillation JSONL (`{"prompt": "...", "completion": "..."}` or `{"messages":
    /// [...]}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Output directory for `cartridge.safetensors` + `cartridge_config.json` (`< 2 MiB`).
    #[arg(long, short)]
    pub out: PathBuf,
    /// Number of learnable prefix embedding slots `K` (`1..=512`).
    #[arg(long, default_value_t = 32)]
    pub slots: usize,
    /// Frozen base quantization (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// Number of epochs.
    #[arg(long, default_value_t = 5)]
    pub epochs: usize,
    /// Examples per optimizer step.
    #[arg(long, default_value_t = 4)]
    pub batch: usize,
    /// Maximum sequence length in tokens.
    #[arg(long, default_value_t = 256)]
    pub max_seq_len: usize,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 2.0e-2)]
    pub lr: f32,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Print static plan without allocating GPU memory and exit.
    #[arg(long)]
    pub plan: bool,
    /// Print static plan as JSON and exit.
    #[arg(long)]
    pub plan_json: bool,
}

/// Arguments for `tensa train merge` (offline zero-VRAM PEFT LoRA merge into safetensors).
#[derive(Debug, Args)]
pub struct TrainMergeArgs {
    /// Local HF base model directory or cached preset (`deepseek-r1-1.5b`, `qwen2.5-0.5b`,
    /// `qwen3-0.6b`, `qwen3-1.7b`).
    #[arg(long)]
    pub model: String,
    /// Trained PEFT LoRA adapter directory (`adapter_config.json` + `adapter_model.safetensors`).
    #[arg(long)]
    pub adapter: PathBuf,
    /// Output directory for the merged standalone HuggingFace model.
    #[arg(long, short)]
    pub out: PathBuf,
}

/// Arguments for `tensa train asr` (zero-PyTorch Cohere Transcribe 2.0 LM-Head LoRA).
#[derive(Debug, Args)]
pub struct TrainAsrArgs {
    /// Cohere Transcribe 2.0 model shorthand (`nano`, `full`), HF repo ID, or local directory.
    #[arg(long, default_value = "nano")]
    pub model: String,
    /// Audio-transcript dataset JSONL (`{"audio": "clip.wav", "text": "target transcript"}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Output directory for BLAKE3-verified `asr_lora.safetensors` bundle.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Language prompt code (`en`, `zh`, `ja`, `fr`, `de`, `es`, `auto`, ...).
    #[arg(long, default_value = "en")]
    pub language: String,
    /// Transcript conditioning mode (`verbatim` or `clean`).
    #[arg(long, default_value = "verbatim")]
    pub mode: String,
    /// Frozen ASR encoder/decoder precision (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "bf16")]
    pub precision: String,
    /// LoRA rank `r` (`1..=512`).
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// LoRA alpha scaling (defaults to `2 * rank`).
    #[arg(long)]
    pub alpha: Option<f32>,
    /// KL-to-base regularization weight (`0.1` prevents catastrophic forgetting on general
    /// speech).
    #[arg(long, default_value_t = 0.1)]
    pub kl_coef: f32,
    /// Training epochs over cached teacher-forcing decoder states.
    #[arg(long, default_value_t = 30)]
    pub epochs: usize,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 3e-3)]
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 1e-2)]
    pub weight_decay: f32,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Arguments for `tensa train auto` (2-flag smart single-GPU training entrypoint).
#[derive(Debug, Args)]
pub struct TrainAutoArgs {
    /// Local dataset (`.parquet`, `.tok.safetensors`, `.jsonl`, `.csv`, `.tsv`, `.md`, `.txt`, or
    /// directory) or Hugging Face dataset URI (`hf:owner/repo[:subset][:split]`).
    #[arg(long)]
    pub data: PathBuf,
    /// Output directory for the trained artifact + `eval_report.json`.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Optional base model preset, local directory, or HF `owner/repo` (auto-selected from GPU
    /// memory and auto-downloaded when omitted).
    #[arg(long)]
    pub model: Option<String>,
    /// Optional held-out evaluation dataset (`.parquet`, `.jsonl`, `.csv`, `.tok.safetensors`, or
    /// `hf:...`; auto 90/10 split when omitted).
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Optional existing PEFT LoRA adapter directory to warm-start from (e.g., SFT -> DPO/GRPO).
    #[arg(long)]
    pub init_adapter: Option<PathBuf>,
    /// Optional system prompt prepended consistently across training, evaluation, and inference.
    #[arg(long)]
    pub system: Option<String>,
    /// Optional directory to write atomic BLAKE3-verified checkpoints after each epoch.
    #[arg(long)]
    pub checkpoint_dir: Option<PathBuf>,
    /// Optional existing atomic checkpoint directory to resume training from.
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// Optional GRPO reward spec when `--data` is a verifiable RL dataset (`exact`, `regex:...`,
    /// `json`, `json-schema:...`, `exit-code:...`).
    #[arg(long)]
    pub reward: Option<String>,
    /// Optional override for number of training epochs.
    #[arg(long)]
    pub epochs: Option<usize>,
    /// Optional override for LoRA rank `r`.
    #[arg(long)]
    pub rank: Option<usize>,
    /// Optional override for maximum sequence length.
    #[arg(long)]
    pub max_seq_len: Option<usize>,
    /// LoRA adapted modules (`all`, `attn`, `mlp`, or comma-separated names).
    #[arg(long, default_value = "all")]
    pub targets: String,
    /// Optional NEFTune uniform embedding noise magnitude (`0.0` disables; e.g. `5.0`).
    #[arg(long, default_value_t = 0.0)]
    pub neftune: f32,
    /// Optional intra-epoch validation interval in optimizer steps (`0` = auto: 200 on large
    /// datasets with >= 400 steps/epoch, end-of-epoch otherwise).
    #[arg(long)]
    pub eval_every_steps: Option<usize>,
    /// Optional intra-epoch atomic checkpoint interval in optimizer steps (`0` = end-of-epoch
    /// only; requires `--checkpoint-dir` or `--resume`).
    #[arg(long, default_value_t = 0)]
    pub save_every_steps: usize,
    /// Optional Hugging Face repository (`owner/name`) to upload the trained adapter to right
    /// after training succeeds (uses `HF_TOKEN`).
    #[arg(long)]
    pub push_to_hub: Option<String>,
    /// Create `--push-to-hub` repository as private if it does not yet exist.
    #[arg(long)]
    pub private: bool,
    /// Print auto-detected dataset type and hyperparameter plan without loading GPU weights.
    #[arg(long)]
    pub dry_run: bool,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Top-level `tensa data` subcommand arguments.
#[derive(Debug, Args)]
pub struct DataArgs {
    /// Data workflow (`inspect`, `synth`, or `pack`).
    #[command(subcommand)]
    pub mode: DataMode,
}

/// Supported dataset preparation workflows.
#[derive(Debug, Subcommand)]
pub enum DataMode {
    /// Pre-training dataset health audit: measures true token lengths, truncation impact, wiped
    /// assistant replies, duplicates, and optional `--fix-out` deduplicated export (zero GPU).
    Inspect(DataInspectArgs),
    /// Synthesize a clean, deduplicated training JSONL dataset from a plain-language idea (and
    /// optional seed examples or docs folder) using either a local GPU model or an
    /// OpenAI-compatible API.
    Synth(DataSynthArgs),
    /// Pre-tokenize any local or `hf:owner/repo[:split]` dataset into a zero-copy `mmap`-ready
    /// `*.tok.safetensors` archive (zero GPU needed).
    Pack(DataPackArgs),
}

/// Arguments for `tensa data inspect`.
#[derive(Debug, Args)]
pub struct DataInspectArgs {
    /// Dataset file/dir (`.parquet`, `.jsonl`, `.csv`, `.tsv`, `.tok.safetensors`) or
    /// `hf:owner/repo[:subset][:split]`.
    #[arg(long)]
    pub data: PathBuf,
    /// Optional held-out evaluation dataset (`.parquet`, `.jsonl`, `.csv`, `.tok.safetensors`,
    /// or `hf:...`) to check for exact and normalized train/eval prompt leakage.
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Target Causal LM preset, local directory, or HF repo (uses its tokenizer + chat template).
    #[arg(long, default_value = "qwen3-1.7b")]
    pub model: String,
    /// Target `--max-seq-len` to audit truncation impact against.
    #[arg(long, default_value_t = 512)]
    pub max_seq_len: usize,
    /// Optional path to write a cleaned, deduplicated JSONL copy (supports `.parquet`, `.csv`,
    /// `.tsv`, and `.jsonl` inputs).
    #[arg(long)]
    pub fix_out: Option<PathBuf>,
    /// When used with `--fix-out`, drop rows whose tokenized sequence exceeds `--max-seq-len`
    /// instead of keeping overlong rows that would be truncated during training.
    #[arg(long)]
    pub drop_truncated: bool,
    /// Print full inspection report as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `tensa eval` (quantitative Base vs multi-adapter evaluation).
#[derive(Debug, Args)]
pub struct EvalArgs {
    /// Base Causal LM preset, local directory, or HF `owner/repo`.
    #[arg(long)]
    pub model: String,
    /// Held-out test dataset (`.parquet`, `.jsonl`, `.csv`, `.tok.safetensors`, or `hf:...`).
    #[arg(long)]
    pub data: PathBuf,
    /// PEFT LoRA adapter(s) to compare against Base (`NAME=PATH` or `PATH`, repeatable).
    #[arg(long = "adapter")]
    pub adapters: Vec<String>,
    /// Optional task verifier metric (`exact`, `contains`, `regex:<pat>`, `json`,
    /// `json-keys:<k1,k2>`, `json-schema:<path>`, `exit-code:<cmd>`, `cmd:<cmd>`).
    #[arg(long)]
    pub metric: Option<String>,
    /// Optional LLM-as-a-Judge model name (e.g. `gpt-4o-mini` or local `tensa serve` model) for
    /// position-swapped blind pairwise A/B evaluation of each adapter vs Base.
    #[arg(long)]
    pub judge: Option<String>,
    /// Optional OpenAI-compatible API base URL for `--judge` (defaults to
    /// `https://api.openai.com/v1` when the API key env var is set, else local
    /// `http://127.0.0.1:8420/v1`).
    #[arg(long)]
    pub judge_api_base: Option<String>,
    /// Environment variable holding the Bearer token for `--judge`.
    #[arg(long, default_value = "OPENAI_API_KEY")]
    pub judge_api_key_env: String,
    /// Base quantization (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// Maximum sequence length in tokens.
    #[arg(long, default_value_t = 512)]
    pub max_seq_len: usize,
    /// Skip the model's `chat_template` for `prompt`/`completion` rows (use raw base-model text
    /// continuation instead of Instruct chat role formatting).
    #[arg(long)]
    pub raw_prompt: bool,
    /// Optional system prompt prepended consistently during evaluation (when omitted and a single
    /// `--adapter` records `system_prompt` in `manifest.json`, it is loaded automatically).
    #[arg(long)]
    pub system: Option<String>,
    /// CI/CD quality gate: exit non-zero if any evaluated adapter's `--metric` pass rate is below
    /// this threshold (`0.0..=1.0`, e.g. `0.9`).
    #[arg(long)]
    pub min_pass_rate: Option<f64>,
    /// CI/CD quality gate: exit non-zero if any evaluated adapter has more regressions vs Base
    /// than this count (e.g. `0`).
    #[arg(long)]
    pub max_regressions: Option<usize>,
    /// CI/CD quality gate: exit non-zero if any evaluated adapter's `--judge` win rate is below
    /// this threshold (`0.0..=1.0`, e.g. `0.6`).
    #[arg(long)]
    pub min_win_rate: Option<f64>,
    /// Maximum newly generated tokens when `--metric`, `--generate`, or `--judge` is active.
    #[arg(long, default_value_t = 96)]
    pub max_new_tokens: usize,
    /// Generate outputs even without `--metric` or `--judge`.
    #[arg(long)]
    pub generate: bool,
    /// Optional cap on number of test examples evaluated.
    #[arg(long)]
    pub max_examples: Option<usize>,
    /// Subprocess verifier timeout in milliseconds.
    #[arg(long, default_value_t = 5000)]
    pub reward_timeout_ms: u64,
    /// Optional path to save full JSON evaluation report (including per-sample outputs,
    /// regressions, and LLM-as-a-Judge summaries).
    #[arg(long, short)]
    pub out: Option<PathBuf>,
    /// Optional previous `tensa eval --out <report.json>` report to reuse its precomputed `base`
    /// candidate outputs & metrics without regenerating base model responses (2-3x faster eval).
    #[arg(long)]
    pub baseline_report: Option<PathBuf>,
    /// Optional path to export failed, regressed, or judge-lost examples as SFT-ready JSONL for
    /// error-driven iterative fine-tuning (`--init-adapter` / `tensa data synth --seed-examples`).
    #[arg(long)]
    pub export_failures: Option<PathBuf>,
    /// Print full JSON report to stdout.
    #[arg(long)]
    pub json: bool,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Arguments for `tensa data pack`.
#[derive(Debug, Args)]
pub struct DataPackArgs {
    /// Source dataset (`.parquet`, `.jsonl`, `.csv`, `.tsv`, `.md`/`.txt` dir, or
    /// `hf:owner/repo[:subset][:split]`).
    #[arg(long)]
    pub data: PathBuf,
    /// Target Causal LM preset, local checkpoint directory, or HF `owner/repo` (provides
    /// `tokenizer.json` and `chat_template`).
    #[arg(long)]
    pub model: String,
    /// Output `.tok.safetensors` file path.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Maximum sequence length in tokens.
    #[arg(long, default_value_t = 512)]
    pub max_seq_len: usize,
    /// Skip the model's `chat_template` for `prompt`/`completion` rows (use raw base-model text
    /// continuation instead of Instruct chat role formatting).
    #[arg(long)]
    pub raw_prompt: bool,
    /// Optional Hugging Face dataset repo (`owner/name`) to upload the packed `.tok.safetensors`
    /// file to (uses `HF_TOKEN`).
    #[arg(long)]
    pub push_to_hub: Option<String>,
    /// Create `--push-to-hub` dataset repository as private if it does not yet exist.
    #[arg(long)]
    pub private: bool,
}

/// Arguments for `tensa data synth`.
#[derive(Debug, Args)]
pub struct DataSynthArgs {
    /// Plain-language description of the capability you want the fine-tuned model to learn.
    #[arg(long)]
    pub idea: String,
    /// Number of training examples to generate.
    #[arg(long, default_value_t = 40)]
    pub count: usize,
    /// Output `.jsonl` file path ready for `tensa train auto --data <OUT>`.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Local Causal LM preset / directory / HF repo used for offline synthesis (ignored when
    /// `--api-base` is set).
    #[arg(long, default_value = "qwen3-1.7b")]
    pub model: String,
    /// Frozen model quantization for local GPU synthesis (`bf16`, `q8`, `q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Optional file with 2–10 hand-written seed examples (JSONL or plain text) to guide style.
    #[arg(long)]
    pub seed_examples: Option<PathBuf>,
    /// Optional directory or file of reference documents (`.md`/`.txt`) to ground examples in.
    #[arg(long)]
    pub docs: Option<PathBuf>,
    /// Optional OpenAI-compatible API base URL (e.g. `https://api.openai.com/v1` or local
    /// `http://127.0.0.1:8420/v1`) instead of loading a local model directly.
    #[arg(long)]
    pub api_base: Option<String>,
    /// Model name passed to `--api-base` (defaults to `gpt-4o-mini` or server default).
    #[arg(long, default_value = "gpt-4o-mini")]
    pub api_model: String,
    /// Environment variable holding the Bearer API key for `--api-base`.
    #[arg(long, default_value = "OPENAI_API_KEY")]
    pub api_key_env: String,
    /// Optional Hugging Face dataset repo (`owner/name`) to upload the synthesized JSONL to (uses
    /// `HF_TOKEN`).
    #[arg(long)]
    pub push_to_hub: Option<String>,
    /// Create `--push-to-hub` dataset repository as private if it does not yet exist.
    #[arg(long)]
    pub private: bool,
    /// Deterministic PRNG seed for local generation.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Arguments for `tensa train run --config train.yaml`.
#[derive(Debug, Args)]
pub struct TrainRunConfigArgs {
    /// Path to a YAML or JSON training recipe file (created with `tensa train init`).
    #[arg(long, short)]
    pub config: PathBuf,
    /// Print static VRAM/step/time plan or dry-run without allocating GPU memory.
    #[arg(long)]
    pub dry_run: bool,
}

/// Arguments for `tensa train sweep --config train.yaml`.
#[derive(Debug, Args)]
pub struct TrainSweepArgs {
    /// Path to a YAML/JSON recipe containing a `sweep:` hyperparameter grid.
    #[arg(long, short)]
    pub config: PathBuf,
    /// Maximum number of grid trials allowed (clamped to `1..=32`).
    #[arg(long, default_value_t = 16)]
    pub max_trials: usize,
    /// Print the expanded hyperparameter grid without loading GPU weights and exit.
    #[arg(long)]
    pub dry_run: bool,
    /// Output final sweep report as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `tensa train init`.
#[derive(Debug, Args)]
pub struct TrainInitArgs {
    /// Output path for the starter YAML recipe file.
    #[arg(long, short, default_value = "train.yaml")]
    pub out: PathBuf,
    /// Overwrite if the file already exists.
    #[arg(long)]
    pub force: bool,
}

/// Arguments for `tensa train tts` (Tier-C pure-neural edge TTS training & native synthesis).
#[derive(Debug, Args)]
pub struct TrainTtsArgs {
    /// Synthetic teacher dataset (`.tcdat`, domain 0).
    #[arg(long)]
    pub synth_data: Option<PathBuf>,
    /// Real studio dataset (`.tcdat`, domain 1).
    #[arg(long)]
    pub studio_data: Option<PathBuf>,
    /// Output directory for checkpoints (`tierc_*_final.safetensors`) and metrics JSON.
    #[arg(long, short, default_value = "ckpt_tierc_tensa")]
    pub out: PathBuf,
    /// Stage 1 mixed-domain Vocos+GAN steps.
    #[arg(long, default_value_t = 22_000)]
    pub s1_steps: usize,
    /// Stage 1 pure-studio fine-tune steps.
    #[arg(long, default_value_t = 5_000)]
    pub s1_ft_steps: usize,
    /// Stage 2 AcousticMini steps.
    #[arg(long, default_value_t = 18_000)]
    pub s2_steps: usize,
    /// Stage 3 end-to-end joint fine-tune steps.
    #[arg(long, default_value_t = 5_000)]
    pub s3_steps: usize,
    /// Stage 1 vocoder batch size.
    #[arg(long, default_value_t = 16)]
    pub bs_voc: usize,
    /// Stage 2/3 acoustic batch size.
    #[arg(long, default_value_t = 16)]
    pub bs_ac: usize,
    /// Step logging interval.
    #[arg(long, default_value_t = 250)]
    pub log: usize,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Disable FP16-input/FP32-acc mixed-precision Conv2d kernels (run pure FP32 everywhere).
    #[arg(long)]
    pub fp32: bool,
    /// Optional checkpoint to resume `VocosMini`.
    #[arg(long)]
    pub resume_vocos: Option<PathBuf>,
    /// Optional checkpoint to resume `AcousticMini`.
    #[arg(long)]
    pub resume_acoustic: Option<PathBuf>,
    /// Train Tier-C v2 `NSF-ISTFTNet-Mini` harmonic-source vocoder (Stage 1 + Gate-1 Oracle WAVs).
    #[arg(long)]
    pub v2_voc: bool,
    /// Train Tier-C v2 `AcousticCfm` (Stage 2: F0/VUV + Flow Matching + Gate-2 sharpness
    /// telemetry).
    #[arg(long)]
    pub v2_ac: bool,
    /// Optional `NSF-ISTFTNet-Mini` checkpoint for Gate-2 E2E WAVs or `--v2-infer`.
    #[arg(long)]
    pub voc_ckpt: Option<PathBuf>,
    /// Optional `AcousticCfm` checkpoint for `--v2-infer`.
    #[arg(long)]
    pub ac_ckpt: Option<PathBuf>,
    /// Use Tier-C v2 (`AcousticCfm` + `NSF-ISTFTNet-Mini`) when `--infer-ids` is set.
    #[arg(long)]
    pub v2_infer: bool,
    /// Gate-1 / Gate-2 eval & checkpoint save interval.
    #[arg(long, default_value_t = 2_000)]
    pub eval_every: usize,
    /// Optional comma-separated phoneme IDs to synthesize directly from `--out` checkpoint dir.
    #[arg(long)]
    pub infer_ids: Option<String>,
    /// Domain ID for synthesis (`0 = synth`, `1 = studio`).
    #[arg(long, default_value_t = 1)]
    pub infer_domain: u32,
    /// Output WAV path when `--infer-ids` is set.
    #[arg(long)]
    pub infer_out: Option<PathBuf>,
    /// Pack one or more `KDAT001` datasets (`PATH:DOMAIN`) into a `TCMEL256` file using pure-Rust
    /// GPU `Vocos-24kHz` 100-bin Mel extraction (writes to `--out` and exits).
    #[arg(long = "pack-kdat-mel256")]
    pub pack_kdat_mel256: Vec<String>,
    /// Pretrained `charactr/vocos-mel-24khz/model.safetensors` path (auto-detected if omitted).
    #[arg(long)]
    pub vocos24k: Option<PathBuf>,
    /// Render an evaluation JSON manifest (`[{"name","ids"}]`) with `AcousticCfm-100 +
    /// Vocos-24kHz` (`--ac-ckpt`, `--mel-stats`, `--out` dir).
    #[arg(long)]
    pub v3_eval_json: Option<PathBuf>,
    /// Path to `mel_stats.json` saved during `AcousticCfm-100` training.
    #[arg(long)]
    pub mel_stats: Option<PathBuf>,
    /// CFM Euler steps for `--v3-eval-json` synthesis.
    #[arg(long, default_value_t = 12)]
    pub cfm_steps: usize,
    /// CFM initial noise temperature for `--v3-eval-json` synthesis.
    #[arg(long, default_value_t = 0.45)]
    pub cfm_temp: f32,
    /// CFM classifier-free guidance scale for `--v3-eval-json` synthesis.
    #[arg(long, default_value_t = 1.35)]
    pub cfm_cfg: f32,
    /// Speaking rate multiplier for `--v3-eval-json` / `--eval-mel-adapter` synthesis.
    #[arg(long, default_value_t = 1.0)]
    pub speed: f32,
    /// Pack frame-aligned `Kokoro -> target` 100-bin Mel pairs (`PATH:DOMAIN`) into a `MELPAIR1`
    /// file (`--kokoro-model`, `--voices`, `--anchor-voice`, `--vocos24k`, `--out`).
    #[arg(long = "pack-kokoro-mel-pairs")]
    pub pack_kokoro_mel_pairs: Vec<String>,
    /// Pretrained or Stage-1 `Kokoro` safetensors model used as frozen source acoustic front-end.
    #[arg(long)]
    pub kokoro_model: Option<PathBuf>,
    /// Packed `Kokoro` voicebank (`voices_zm.safetensors`, auto-detected if omitted).
    #[arg(long)]
    pub voices: Option<PathBuf>,
    /// Fixed anchor voice name inside `--voices` (`zm_056` default).
    #[arg(long, default_value = "zm_056")]
    pub anchor_voice: String,
    /// Train pure-Rust `MelVoiceAdapter` on a `MELPAIR1` dataset (`--out`, `--s2-steps`,
    /// `--bs-ac`).
    #[arg(long)]
    pub train_mel_adapter: Option<PathBuf>,
    /// Peak learning rate for `--train-mel-adapter`.
    #[arg(long, default_value_t = 3.0e-4)]
    pub adapter_lr: f32,
    /// Render an evaluation JSON manifest (`[{"name","ids"}]`) with `Kokoro -> MelVoiceAdapter ->
    /// Vocos24k`.
    #[arg(long)]
    pub eval_mel_adapter: Option<PathBuf>,
    /// Residual blending strength `alpha` for `--eval-mel-adapter` (`0.0 = raw Kokoro->Vocos`,
    /// `1.0 = full adapter`).
    #[arg(long, default_value_t = 1.0)]
    pub adapter_alpha: f32,
}

/// Arguments for `tensa train runs` (SQLite run history viewer).
#[derive(Debug, Args)]
pub struct TrainRunsArgs {
    /// Maximum number of recent runs to display.
    #[arg(long, default_value_t = 20)]
    pub limit: usize,
    /// Output runs as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Entrypoint for `tensa train`.
pub fn run_train(args: TrainArgs) -> Result<()> {
    match args.mode {
        TrainMode::Auto(a) => run_train_auto(a),
        TrainMode::Run(a) => run_train_from_config(a),
        TrainMode::Sweep(a) => run_train_sweep(a),
        TrainMode::Init(a) => run_train_init(a),
        TrainMode::Sft(a) => run_train_sft(a),
        TrainMode::Dpo(a) => run_train_dpo(a),
        TrainMode::Grpo(a) => run_train_grpo(a),
        TrainMode::Router(a) => run_train_router(a),
        TrainMode::Cartridge(a) => run_train_cartridge(a),
        TrainMode::Merge(a) => run_train_merge(a),
        TrainMode::Asr(a) => run_train_asr(a),
        TrainMode::Tts(a) => run_train_tts(a),
        TrainMode::Runs(a) => run_train_runs(a),
        #[cfg(feature = "decide")]
        TrainMode::Decider(d) => match d.mode {
            DeciderTrainMode::Lora(a) => run_train_lora(a),
            DeciderTrainMode::Head(a) => run_train_head(a),
            DeciderTrainMode::Rl(a) => run_train_rl(a),
        },
        #[cfg(not(feature = "decide"))]
        TrainMode::Decider(_) => bail!(
            "Strands Decider training modes require the `decide` Cargo feature (rebuild with \
             `--features decide`)"
        ),
    }
}

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB_F64: f64 = 1024.0 * 1024.0;

#[cfg(feature = "decide")]
const MAX_DATASET_BYTES: u64 = 128 * 1024 * 1024;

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

    #[test]
    fn test_should_parse_lm_quant_and_grpo_advantage_modes() {
        assert_eq!(parse_lm_quant("bf16", 64).expect("bf16"), LmQuantMode::Bf16);
        assert_eq!(
            parse_lm_quant("q4", 64).expect("q4"),
            LmQuantMode::Q4 { group_size: 64 }
        );
        assert_eq!(
            parse_lm_quant("Q8", 128).expect("q8"),
            LmQuantMode::Q8 { group_size: 128 }
        );
        assert!(parse_lm_quant("int2", 64).is_err());

        assert_eq!(
            parse_lm_advantage("grpo").expect("grpo"),
            LmAdvantageMode::GrpoNormalized
        );
        assert_eq!(
            parse_lm_advantage("rloo").expect("rloo"),
            LmAdvantageMode::Rloo
        );
        assert_eq!(
            parse_lm_advantage("dr_grpo").expect("dr_grpo"),
            LmAdvantageMode::DrGrpoCentered
        );
        assert!(parse_lm_advantage("unknown").is_err());

        assert!((score_grpo_completion("The answer is 42.", "42") - 1.0).abs() < 1e-6);
        assert!((score_grpo_completion("wrong", "42") - 0.0).abs() < 1e-6);
    }
}

// ===========================================================================
// Stage A: General Dense Causal LM Training (`tensa train sft | dpo | grpo`)
// ===========================================================================

pub fn parse_lm_quant(raw: &str, group_size: u32) -> Result<LmQuantMode> {
    if !matches!(group_size, 32 | 64 | 128) {
        bail!("--group-size must be 32, 64, or 128, got {group_size}");
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" => Ok(LmQuantMode::Bf16),
        "q8" => Ok(LmQuantMode::Q8 { group_size }),
        "q4" => Ok(LmQuantMode::Q4 { group_size }),
        other => bail!("invalid --quant `{other}`: expected `bf16`, `q8`, or `q4`"),
    }
}

fn parse_lm_advantage(raw: &str) -> Result<LmAdvantageMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "grpo" => Ok(LmAdvantageMode::GrpoNormalized),
        "rloo" => Ok(LmAdvantageMode::Rloo),
        "dr_grpo" | "drgrpo" => Ok(LmAdvantageMode::DrGrpoCentered),
        other => bail!("invalid --algo `{other}`: expected `grpo`, `rloo`, or `dr_grpo`"),
    }
}

#[allow(clippy::disallowed_methods)]
pub fn resolve_causal_lm_dir(spec: &str) -> Result<PathBuf> {
    let direct = PathBuf::from(spec);
    if direct.is_dir() && direct.join("config.json").is_file() {
        return Ok(direct);
    }
    let repo_id = match spec.trim().to_ascii_lowercase().as_str() {
        "deepseek-r1-1.5b" | "r1-1.5b" => "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "qwen2.5-0.5b" => "Qwen/Qwen2.5-0.5B-Instruct",
        "qwen3-0.6b" => "Qwen/Qwen3-0.6B",
        "qwen3-1.7b" => "Qwen/Qwen3-1.7B",
        "llama3-1b" | "llama-3.2-1b" => "meta-llama/Llama-3.2-1B-Instruct",
        "llama3-3b" | "llama-3.2-3b" => "meta-llama/Llama-3.2-3B-Instruct",
        "gemma-2-2b" => "google/gemma-2-2b-it",
        "gemma-3-1b" => "google/gemma-3-1b-it",
        "gemma-3-4b" => "google/gemma-3-4b-it",
        other if other.contains('/') => spec.trim(),
        _ => bail!(
            "model `{spec}` is neither a local checkpoint directory nor a known Causal LM preset \
             (`deepseek-r1-1.5b`, `qwen2.5-0.5b`, `qwen3-0.6b`, `qwen3-1.7b`, `llama-3.2-1b`, \
             `llama-3.2-3b`, `gemma-2-2b`, `gemma-3-1b`, `gemma-3-4b`, or `owner/repo`)"
        ),
    };
    if let Some(hub) = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        })
    {
        let snapshots = hub
            .join(format!("models--{}", repo_id.replace('/', "--")))
            .join("snapshots");
        if let Ok(rd) = std::fs::read_dir(&snapshots) {
            let mut dirs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_dir()
                        && p.join("config.json").is_file()
                        && p.join("tokenizer.json").is_file()
                })
                .collect();
            dirs.sort();
            if let Some(found) = dirs.pop() {
                return Ok(found);
            }
        }
    }

    // Zero-Python automatic download from Hugging Face Hub (resumable, respects HF_HUB_OFFLINE).
    let opts = crate::hub::HubOptions::from_env(None, false);
    if opts.offline {
        bail!(
            "cached snapshot for `{repo_id}` not found and offline mode is active; run `tensa \
             pull {spec}` or pass `--model <LOCAL_DIR>`"
        );
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("failed to initialize async runtime for Hugging Face Hub download")?;
    let resolved = rt
        .block_on(crate::hub::resolve_or_download_model(
            repo_id, None, None, &opts,
        ))
        .with_context(|| format!("failed to auto-download `{repo_id}` via Hugging Face Hub"))?;
    Ok(resolved.model_dir)
}

fn score_grpo_completion(decoded: &str, expected_answer: &str) -> f32 {
    let ans = expected_answer.trim();
    if ans.is_empty() {
        return 0.0;
    }
    let text = decoded.trim();
    if text.eq_ignore_ascii_case(ans) || text.contains(ans) {
        1.0
    } else if text
        .to_ascii_lowercase()
        .contains(&ans.to_ascii_lowercase())
    {
        0.75
    } else {
        0.0
    }
}

fn maybe_print_plan(
    model_dir: &Path,
    data_path: &Path,
    req: &TrainPlanRequest,
    plan_flag: bool,
    plan_json_flag: bool,
) -> Result<bool> {
    if !plan_flag && !plan_json_flag {
        return Ok(false);
    }

    let cfg = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
    let mut plan_req = req.clone();
    if plan_req.num_examples == 0 {
        plan_req.num_examples = count_jsonl_examples(data_path).unwrap_or(1);
    }
    if plan_req.local_vram_budget_bytes == 0 {
        plan_req.local_vram_budget_bytes = probe_local_vram_budget_bytes();
    }
    let plan = estimate_training_plan(&cfg, &plan_req)?;

    let mut out = io::stdout().lock();
    if plan_json_flag {
        writeln!(out, "{}", serde_json::to_string_pretty(&plan)?)?;
    } else {
        write!(out, "{}", plan.format_table())?;
    }
    Ok(true)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_train_sft(args: TrainSftArgs) -> Result<()> {
    if args.epochs == 0 || args.batch == 0 || args.micro_batch == 0 {
        bail!("--epochs, --batch, and --micro-batch must be >= 1");
    }
    if !args.lr.is_finite() || args.lr <= 0.0 {
        bail!("--lr must be finite and > 0");
    }
    let quant_mode = parse_lm_quant(&args.quant, args.group_size)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let eval_path = match &args.eval_data {
        Some(p) => Some(resolve_dataset_input(&p.to_string_lossy())?),
        None => None,
    };

    let plan_req = TrainPlanRequest {
        mode: TrainPlanMode::Sft,
        quant: quant_mode,
        rank: args.rank,
        targets: LmLoraTarget::all(),
        layer_range: None,
        optim_8bit: args.optim_8bit,
        num_examples: args.max_examples.unwrap_or(0),
        epochs: args.epochs,
        batch_size: args.batch,
        micro_batch: args.micro_batch,
        max_seq_len: args.max_seq_len,
        group_size: 1,
        cartridge_slots: 0,
        router_layers: 0,
        local_vram_budget_bytes: 0,
    };
    if maybe_print_plan(&model_dir, &data_path, &plan_req, args.plan, args.plan_json)? {
        return Ok(());
    }

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "sft",
                "local",
                &args.model,
                &args.quant,
                args.rank,
                &args.out,
                &serde_json::json!({}),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for SFT")?,
    );
    let mut out = io::stdout().lock();

    let t_load = Instant::now();
    let model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, quant_mode)?
            .with_system_prompt(args.system.as_deref()),
    );
    let cfg = model.config();
    let eos = cfg.eos_token_ids.first().copied();

    writeln!(
        out,
        "tensa train sft | device={} | family={:?} ({}L D={} V={}) | quant={quant_mode:?} | \
         base={:.2} GiB (linear={:.2} GiB) | loaded in {:.2}s",
        backend.device_name(),
        cfg.family,
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.vocab_size,
        model.memory_bytes() as f64 / GIB_F64,
        model.linear_memory_bytes() as f64 / GIB_F64,
        t_load.elapsed().as_secs_f64(),
    )?;

    let tok_hash = compute_tokenizer_fingerprint(&model_dir);
    let fallback_tpl = ChatTemplate::fallback_chatml();
    let active_tpl = if args.raw_prompt {
        &fallback_tpl
    } else {
        model.chat_template()
    };
    let tpl_hash = if args.raw_prompt {
        format!("{tok_hash}_raw")
    } else {
        tok_hash.clone()
    };
    let (tok_ds, cache_path, cache_hit) = load_or_build_tokenized_dataset(
        &data_path,
        &default_tok_cache_dir(),
        model.tokenizer(),
        &tok_hash,
        active_tpl,
        &tpl_hash,
        eos,
        args.max_seq_len,
    )?;
    let meta = tok_ds.meta();
    writeln!(
        out,
        "  tok_cache ({}) : {} examples | {} tok (p50={} p95={} max={}) | {}",
        if cache_hit { "mmap hit" } else { "built+mmap" },
        meta.num_examples,
        meta.total_tokens,
        meta.p50_len,
        meta.p95_len,
        meta.max_len,
        cache_path.display(),
    )?;
    let train_count = args
        .max_examples
        .filter(|&c| c > 0)
        .map_or(tok_ds.len(), |c| c.min(tok_ds.len()));
    let eval_ex = match &eval_path {
        Some(p) => Some(load_sft_jsonl_with_template(
            p,
            model.tokenizer(),
            model.chat_template(),
            eos,
            args.max_seq_len,
        )?),
        None => None,
    };

    let alpha = args.alpha.unwrap_or((args.rank * 2) as f32);
    let parsed_targets = LmLoraTarget::parse_spec(&args.targets)?;
    let lora_cfg = CausalLoraConfig {
        rank: args.rank,
        alpha,
        targets: parsed_targets,
        weight_decay: args.weight_decay,
        lora_plus_b_lr_ratio: args.lora_plus,
        optimizer_8bit: args.optim_8bit,
        seed: args.seed,
        neftune_noise_alpha: args.neftune,
        ..CausalLoraConfig::default()
    };
    let mut trainer = CausalLoraTrainer::new(Arc::clone(&model), lora_cfg)?;
    let mut start_epoch = 0_usize;
    let mut start_cursor = 0_usize;
    let mut rng = SplitMix64::new(args.seed);

    if let Some(ref resume_dir) = args.resume {
        let meta = trainer.load_state(resume_dir)?;
        start_epoch = meta.epoch;
        start_cursor = meta.data_cursor;
        rng = SplitMix64::from_state(meta.rng_state);
        writeln!(
            out,
            "  resumed atomic state from `{}` (step={} epoch={} cursor={})",
            resume_dir.display(),
            meta.step,
            meta.epoch,
            meta.data_cursor,
        )?;
    } else if let Some(ref init_dir) = args.init_adapter {
        trainer.load_peft(init_dir)?;
        writeln!(
            out,
            "  warm-started LoRA weights from `--init-adapter {}`",
            init_dir.display()
        )?;
    }

    writeln!(
        out,
        "  examples={} (streaming mmap) | rank={} alpha={} | lora_plus={:.1}x | optim={} | \
         trainable={:.2}M | trainer_mem={:.1} MiB (CCE=1.00 MiB)",
        train_count,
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
    )?;

    let mut best_val_nll: Option<f64> = None;
    let mut best_snap = None;
    if let Some(ref evals) = eval_ex {
        let mut nll_sum = 0.0_f64;
        let mut tok_sum = 0_usize;
        for ex in evals {
            let f = trainer.forward_logprobs(ex, true)?;
            nll_sum += f.mean_nll * (f.supervised_tokens as f64);
            tok_sum += f.supervised_tokens;
        }
        let mean_nll = nll_sum / (tok_sum.max(1) as f64);
        best_val_nll = Some(mean_nll);
        best_snap = Some(trainer.snapshot()?);
        writeln!(
            out,
            "  initial eval ({} ex, {tok_sum} tok): nll={mean_nll:.4} ppl={:.2}",
            evals.len(),
            mean_nll.exp(),
        )?;
    }

    let steps_per_epoch = train_count.div_ceil(args.batch);
    let total_steps = steps_per_epoch * args.epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let mut order: Vec<usize> = (0..train_count).collect();
    let t_start = Instant::now();
    let mut effective_mb = args.micro_batch.min(args.batch);
    let metrics_writer = MetricsWriter::create(&args.out).ok();
    let mut initial_train_nll: Option<f64> = None;
    let mut last_train_nll = 0.0_f64;
    let mut stale_eval_epochs = 0_usize;
    let mut early_stopped = false;
    let mut last_eval_step = 0_u64;
    let mut epochs_completed = 0_usize;

    for epoch in start_epoch..args.epochs {
        let mut ep_rng = SplitMix64::new(args.seed.wrapping_add(epoch as u64 + 1));
        ep_rng.shuffle(&mut order);
        let t_ep = Instant::now();
        let mut ep_nll_sum = 0.0_f64;
        let mut ep_sup_toks = 0_usize;
        let mut ep_total_toks = 0_usize;
        let mut cursor = if epoch == start_epoch {
            start_cursor.min(order.len())
        } else {
            0
        };

        while cursor < order.len() {
            let end = (cursor + args.batch).min(order.len());
            let slice = &order[cursor..end];
            // Stream ONLY this mini-batch from `mmap` into host memory.
            let batch_owned: Vec<CausalExample> = slice
                .iter()
                .filter_map(|&idx| tok_ds.get_example(idx))
                .collect();
            let batch_refs: Vec<&CausalExample> = batch_owned.iter().collect();
            let local_indices: Vec<usize> = (0..batch_owned.len()).collect();
            let total_sup: usize = batch_owned
                .iter()
                .map(CausalExample::supervised_tokens)
                .sum();
            let inv_sup = 1.0_f32 / (total_sup.max(1) as f32);
            let step_idx = usize::try_from(trainer.step()).unwrap_or(usize::MAX);
            let lr = cosine_lr(step_idx, total_steps, warmup_steps, args.lr);

            let ((step_nll, step_sup, step_toks, opt), used_mb) =
                run_with_oom_backoff(effective_mb.min(batch_owned.len().max(1)), |mb| {
                    trainer.zero_grad()?;
                    let mut nll_acc = 0.0_f64;
                    let mut sup_acc = 0_usize;
                    let mut tok_acc = 0_usize;
                    if args.pack_tokens > 0 {
                        let packs = pack_indices_by_token_budget(
                            &local_indices,
                            &batch_owned,
                            args.pack_tokens,
                            mb,
                        );
                        for pack in packs {
                            let pack_refs: Vec<&CausalExample> =
                                pack.iter().filter_map(|&i| batch_owned.get(i)).collect();
                            let stats = trainer.forward_backward_sft_batch(&pack_refs, inv_sup)?;
                            for (ex, st) in pack_refs.iter().zip(stats) {
                                nll_acc += st.mean_nll * (st.supervised_tokens as f64);
                                sup_acc += st.supervised_tokens;
                                tok_acc += ex.seq_len();
                            }
                        }
                    } else {
                        for chunk in batch_refs.chunks(mb) {
                            let stats = trainer.forward_backward_sft_batch(chunk, inv_sup)?;
                            for (ex, st) in chunk.iter().zip(stats) {
                                nll_acc += st.mean_nll * (st.supervised_tokens as f64);
                                sup_acc += st.supervised_tokens;
                                tok_acc += ex.seq_len();
                            }
                        }
                    }
                    let opt = trainer.optim_step(lr)?;
                    Ok((nll_acc, sup_acc, tok_acc, opt))
                })?;

            effective_mb = effective_mb.min(used_mb);
            cursor = end;
            ep_nll_sum += step_nll;
            ep_sup_toks += step_sup;
            ep_total_toks += step_toks;
            let _ = rng.next_u64();

            let cur_step = trainer.step();
            let elapsed = t_ep.elapsed().as_secs_f64().max(1e-6);
            let mean_nll = ep_nll_sum / (ep_sup_toks.max(1) as f64);
            let tps = ep_total_toks as f64 / elapsed;
            if initial_train_nll.is_none() {
                initial_train_nll = Some(mean_nll);
            }
            last_train_nll = mean_nll;
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(cur_step, epoch + 1, "train");
                rec.nll = Some(mean_nll);
                rec.lr = Some(opt.lr);
                rec.grad_norm = Some(f64::from(opt.grad_norm));
                rec.tok_per_sec = Some(tps);
                let _ = mw.append(&rec);
            }
            if cur_step == 1 || cur_step.is_multiple_of(5) || cursor >= order.len() {
                writeln!(
                    out,
                    "  [epoch {}/{} step {cur_step}] lr={:.2e} nll={mean_nll:.4} ppl={:.2} \
                     gnorm={:.3} | {tps:.0} tok/s | gpu={:.2} GiB",
                    epoch + 1,
                    args.epochs,
                    opt.lr,
                    mean_nll.exp(),
                    opt.grad_norm,
                    backend.current_allocated_bytes() as f64 / GIB_F64,
                )?;
                out.flush()?;
            }
            if args.save_every > 0
                && cur_step.is_multiple_of(args.save_every)
                && let Some(ref ckpt_dir) = args.checkpoint_dir
            {
                let _ = trainer.save_state(ckpt_dir, epoch, cursor, rng.state())?;
            }
            if args.eval_every_steps > 0
                && cur_step.is_multiple_of(args.eval_every_steps as u64)
                && let Some(ref evals) = eval_ex
            {
                let mut nll_sum = 0.0_f64;
                let mut tok_sum = 0_usize;
                for ex in evals {
                    let f = trainer.forward_logprobs(ex, true)?;
                    nll_sum += f.mean_nll * (f.supervised_tokens as f64);
                    tok_sum += f.supervised_tokens;
                }
                let val_nll = nll_sum / (tok_sum.max(1) as f64);
                last_eval_step = cur_step;
                let improved = best_val_nll.is_none_or(|b| val_nll < b - 1e-4);
                if improved {
                    best_val_nll = Some(val_nll);
                    best_snap = Some(trainer.snapshot()?);
                    stale_eval_epochs = 0;
                } else {
                    stale_eval_epochs += 1;
                }
                if let Some(ref mw) = metrics_writer {
                    let mut rec = MetricRecord::new(cur_step, epoch + 1, "eval");
                    rec.nll = Some(val_nll);
                    let _ = mw.append(&rec);
                }
                writeln!(
                    out,
                    "  [eval epoch {}/{} step {cur_step}] val_nll={val_nll:.4} ppl={:.2} \
                     best={:.4} ({})",
                    epoch + 1,
                    args.epochs,
                    val_nll.exp(),
                    best_val_nll.unwrap_or(val_nll),
                    if improved { "best" } else { "plateau" },
                )?;
                out.flush()?;
                if args.early_stop_patience > 0 && stale_eval_epochs >= args.early_stop_patience {
                    early_stopped = true;
                    break;
                }
            }
        }
        if early_stopped {
            epochs_completed = epoch + 1;
            break;
        }
        epochs_completed = epoch + 1;

        if let Some(ref evals) = eval_ex
            && trainer.step() != last_eval_step
        {
            let mut nll_sum = 0.0_f64;
            let mut tok_sum = 0_usize;
            for ex in evals {
                let f = trainer.forward_logprobs(ex, true)?;
                nll_sum += f.mean_nll * (f.supervised_tokens as f64);
                tok_sum += f.supervised_tokens;
            }
            let val_nll = nll_sum / (tok_sum.max(1) as f64);
            let improved = best_val_nll.is_none_or(|b| val_nll < b - 1e-4);
            if improved {
                best_val_nll = Some(val_nll);
                best_snap = Some(trainer.snapshot()?);
                stale_eval_epochs = 0;
            } else {
                stale_eval_epochs += 1;
            }
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(trainer.step(), epoch + 1, "eval");
                rec.nll = Some(val_nll);
                let _ = mw.append(&rec);
            }
            writeln!(
                out,
                "  [val epoch {}/{}] nll={val_nll:.4} ppl={:.2} (best={:.4}{})",
                epoch + 1,
                args.epochs,
                val_nll.exp(),
                best_val_nll.unwrap_or(val_nll),
                if improved { ", best" } else { "" },
            )?;
            if args.early_stop_patience > 0 && stale_eval_epochs >= args.early_stop_patience {
                writeln!(
                    out,
                    "  early stopping triggered after {} non-improving eval epoch(s); restoring \
                     best snapshot",
                    stale_eval_epochs
                )?;
                break;
            }
        }
    }

    if let Some(ref snap) = best_snap {
        trainer.restore_snapshot(snap)?;
    }

    if let Some(ref ckpt_dir) = args.checkpoint_dir {
        let _ = trainer.save_state(ckpt_dir, epochs_completed, 0, rng.state())?;
        writeln!(out, "  saved atomic full state to `{}`", ckpt_dir.display())?;
    }

    let digest = blake3::hash(args.data.to_string_lossy().as_bytes())
        .to_hex()
        .to_string();
    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    trainer.export_peft(&args.out, &digest)?;
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }
    let elapsed_s = t_start.elapsed().as_secs_f64();
    let _ = write_model_card(
        &args.out,
        &ModelCardSpec {
            mode: "sft".to_owned(),
            base_model: args.model.clone(),
            quant: args.quant.clone(),
            rank: args.rank,
            alpha,
            epochs: epochs_completed,
            steps: trainer.step(),
            lr: args.lr,
            train_examples: train_count,
            val_examples: eval_ex.as_ref().map_or(0, Vec::len),
            initial_loss: initial_train_nll.unwrap_or(last_train_nll),
            final_loss: last_train_nll,
            best_val_nll,
            elapsed_secs: elapsed_s,
            comparisons: Vec::new(),
        },
    );
    run_guard.succeed(&serde_json::json!({
        "steps": trainer.step(),
        "best_val_nll": best_val_nll,
        "final_train_nll": last_train_nll,
        "elapsed_secs": elapsed_s,
    }));
    writeln!(
        out,
        "\nExported Causal LM PEFT adapter to `{}` in {elapsed_s:.2}s total.",
        args.out.display(),
    )?;
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn run_train_dpo(args: TrainDpoArgs) -> Result<()> {
    if args.epochs == 0 || args.batch == 0 {
        bail!("--epochs and --batch must be >= 1");
    }
    let quant_mode = parse_lm_quant(&args.quant, args.group_size)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let plan_req = TrainPlanRequest {
        mode: TrainPlanMode::Dpo,
        quant: quant_mode,
        rank: args.rank,
        targets: LmLoraTarget::all(),
        layer_range: None,
        optim_8bit: args.optim_8bit,
        num_examples: args.max_examples.unwrap_or(0),
        epochs: args.epochs,
        batch_size: args.batch,
        micro_batch: 1,
        max_seq_len: args.max_seq_len,
        group_size: 1,
        cartridge_slots: 0,
        router_layers: 0,
        local_vram_budget_bytes: 0,
    };
    if maybe_print_plan(&model_dir, &data_path, &plan_req, args.plan, args.plan_json)? {
        return Ok(());
    }
    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "dpo",
                "local",
                &args.model,
                &args.quant,
                args.rank,
                &args.out,
                &serde_json::json!({ "beta": args.beta }),
            )
        },
    );
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for DPO")?,
    );
    let mut out = io::stdout().lock();

    let model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, quant_mode)?
            .with_system_prompt(args.system.as_deref()),
    );
    let eos = model.config().eos_token_ids.first().copied();
    let mut pairs = load_dpo_dataset(
        &data_path,
        model.tokenizer(),
        model.chat_template(),
        eos,
        args.max_seq_len,
    )?;
    if let Some(cap) = args.max_examples
        && cap > 0
        && cap < pairs.len()
    {
        pairs.truncate(cap);
    }

    let alpha = args.alpha.unwrap_or((args.rank * 2) as f32);
    let parsed_targets = LmLoraTarget::parse_spec(&args.targets)?;
    let mut trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: args.rank,
            alpha,
            targets: parsed_targets,
            weight_decay: args.weight_decay,
            lora_plus_b_lr_ratio: args.lora_plus,
            optimizer_8bit: args.optim_8bit,
            seed: args.seed,
            ..CausalLoraConfig::default()
        },
    )?;
    let mut start_epoch = 0_usize;
    let mut ref_snap = None;
    if let Some(ref resume_dir) = args.resume {
        let meta = trainer.load_state(resume_dir)?;
        start_epoch = meta.epoch;
        writeln!(
            out,
            "  resumed DPO state from step={} epoch={}",
            meta.step, meta.epoch
        )?;
    } else if let Some(ref init_dir) = args.init_adapter {
        trainer.load_peft(init_dir)?;
        ref_snap = Some(trainer.snapshot()?);
        writeln!(
            out,
            "  warm-started DPO LoRA from `--init-adapter {}` (reference anchored to SFT \
             snapshot, 0 extra VRAM)",
            init_dir.display()
        )?;
    }

    let eval_pairs = if let Some(ref ev) = args.eval_data {
        let ev_path = resolve_dataset_input(&ev.to_string_lossy())?;
        load_dpo_dataset(
            &ev_path,
            model.tokenizer(),
            model.chat_template(),
            eos,
            args.max_seq_len,
        )?
    } else if pairs.len() >= 10 {
        let val_n = (pairs.len() / 10).max(1);
        pairs.split_off(pairs.len() - val_n)
    } else {
        Vec::new()
    };

    writeln!(
        out,
        "tensa train dpo | device={} | train_pairs={} val_pairs={} | beta={:.3} | \
         quant={quant_mode:?} | optim={}",
        backend.device_name(),
        pairs.len(),
        eval_pairs.len(),
        args.beta,
        if args.optim_8bit {
            "AdamW-8bit"
        } else {
            "AdamW-FP32"
        },
    )?;

    let total_steps = pairs.len().div_ceil(args.batch) * args.epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    let t_start = Instant::now();
    let metrics_writer = MetricsWriter::create(&args.out).ok();
    let mut watchdog = RlCollapseMonitor::new(0);
    let mut initial_loss: Option<f64> = None;
    let mut last_loss = 0.0_f64;
    let mut best_val_loss: Option<f64> = None;
    let mut best_val_acc: Option<f64> = None;
    let mut best_snap = None;
    let mut stale_epochs = 0_usize;

    for epoch in start_epoch..args.epochs {
        let mut rng = SplitMix64::new(args.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut order);
        for chunk in order.chunks(args.batch) {
            let batch_refs: Vec<_> = chunk.iter().filter_map(|&i| pairs.get(i)).collect();
            let step_idx = usize::try_from(trainer.step()).unwrap_or(usize::MAX);
            let lr = cosine_lr(step_idx, total_steps, warmup_steps, args.lr);
            let st = dpo_step_batch_with_ref(
                &mut trainer,
                &batch_refs,
                args.beta,
                lr,
                ref_snap.as_ref(),
            )?;
            if initial_loss.is_none() {
                initial_loss = Some(st.mean_loss);
            }
            last_loss = st.mean_loss;
            let warnings = watchdog.check_dpo(st.mean_margin);
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(st.optim.step, epoch + 1, "dpo");
                rec.nll = Some(st.mean_loss);
                rec.lr = Some(st.optim.lr);
                rec.grad_norm = Some(f64::from(st.optim.grad_norm));
                rec.reward_margin = Some(st.mean_margin);
                rec.warnings = warnings.clone();
                let _ = mw.append(&rec);
            }
            writeln!(
                out,
                "  [epoch {}/{} step {}] lr={:.2e} loss={:.4} margin={:+.3} reward_acc={:.1}% \
                 gnorm={:.3}",
                epoch + 1,
                args.epochs,
                st.optim.step,
                st.optim.lr,
                st.mean_loss,
                st.mean_margin,
                st.reward_accuracy * 100.0,
                st.optim.grad_norm,
            )?;
            for w in &warnings {
                writeln!(out, "  [watchdog] {w}")?;
            }
            out.flush()?;
        }

        if !eval_pairs.is_empty() {
            let ev =
                eval_dpo_dataset_with_ref(&mut trainer, &eval_pairs, args.beta, ref_snap.as_ref())?;
            let improved = best_val_loss.is_none_or(|b| ev.mean_loss < b - 1e-4);
            if improved {
                best_val_loss = Some(ev.mean_loss);
                best_val_acc = Some(ev.accuracy);
                best_snap = Some(trainer.snapshot()?);
                stale_epochs = 0;
            } else {
                stale_epochs += 1;
            }
            let early_stop =
                args.early_stop_patience > 0 && stale_epochs >= args.early_stop_patience;
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(trainer.step(), epoch + 1, "eval");
                rec.nll = Some(ev.mean_loss);
                rec.reward_margin = Some(ev.mean_margin);
                let _ = mw.append(&rec);
            }
            writeln!(
                out,
                "  [val epoch {}/{}] dpo_loss={:.4} pref_acc={:.1}% margin={:+.3} ({}{})",
                epoch + 1,
                args.epochs,
                ev.mean_loss,
                ev.accuracy * 100.0,
                ev.mean_margin,
                if improved { "best" } else { "plateau" },
                if early_stop { ", early stop" } else { "" },
            )?;
            out.flush()?;
            if early_stop {
                break;
            }
        }
    }

    if let Some(ref snap) = best_snap {
        trainer.restore_snapshot(snap)?;
    }

    if let Some(ref ckpt_dir) = args.checkpoint_dir {
        let _ = trainer.save_state(ckpt_dir, args.epochs, 0, args.seed)?;
    }
    let digest = blake3::hash(args.data.to_string_lossy().as_bytes())
        .to_hex()
        .to_string();
    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    trainer.export_peft(&args.out, &digest)?;
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }
    let elapsed_s = t_start.elapsed().as_secs_f64();
    let _ = write_model_card(
        &args.out,
        &ModelCardSpec {
            mode: "dpo".to_owned(),
            base_model: args.model.clone(),
            quant: args.quant.clone(),
            rank: args.rank,
            alpha,
            epochs: args.epochs,
            steps: trainer.step(),
            lr: args.lr,
            train_examples: pairs.len(),
            val_examples: eval_pairs.len(),
            initial_loss: initial_loss.unwrap_or(last_loss),
            final_loss: last_loss,
            best_val_nll: best_val_loss,
            elapsed_secs: elapsed_s,
            comparisons: Vec::new(),
        },
    );
    run_guard.succeed(&serde_json::json!({
        "steps": trainer.step(),
        "final_loss": last_loss,
        "best_val_nll": best_val_loss,
        "val_pref_acc": best_val_acc,
        "elapsed_secs": elapsed_s,
    }));
    writeln!(
        out,
        "\nExported DPO PEFT adapter to `{}` in {elapsed_s:.2}s total.",
        args.out.display(),
    )?;
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn run_train_grpo(args: TrainGrpoArgs) -> Result<()> {
    if args.epochs == 0 || args.batch == 0 {
        bail!("--epochs and --batch must be >= 1");
    }
    let quant_mode = parse_lm_quant(&args.quant, args.group_size_quant)?;
    let adv_mode = parse_lm_advantage(&args.algo)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let plan_req = TrainPlanRequest {
        mode: TrainPlanMode::Grpo,
        quant: quant_mode,
        rank: args.rank,
        targets: LmLoraTarget::all(),
        layer_range: None,
        optim_8bit: args.optim_8bit,
        num_examples: args.max_examples.unwrap_or(0),
        epochs: args.epochs,
        batch_size: args.batch,
        micro_batch: 1,
        max_seq_len: args.max_prompt_len.saturating_add(args.max_new_tokens),
        group_size: args.group_size,
        cartridge_slots: 0,
        router_layers: 0,
        local_vram_budget_bytes: 0,
    };
    if maybe_print_plan(&model_dir, &data_path, &plan_req, args.plan, args.plan_json)? {
        return Ok(());
    }
    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "grpo",
                "local",
                &args.model,
                &args.quant,
                args.rank,
                &args.out,
                &serde_json::json!({ "algo": args.algo, "groupSize": args.group_size }),
            )
        },
    );
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for GRPO")?,
    );
    let mut out = io::stdout().lock();

    let model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, quant_mode)?
            .with_system_prompt(args.system.as_deref()),
    );
    let mut prompts = load_grpo_dataset(
        &data_path,
        model.tokenizer(),
        model.chat_template(),
        args.max_prompt_len,
    )?;
    if let Some(cap) = args.max_examples
        && cap > 0
        && cap < prompts.len()
    {
        prompts.truncate(cap);
    }

    let alpha = args.alpha.unwrap_or((args.rank * 2) as f32);
    let parsed_targets = LmLoraTarget::parse_spec(&args.targets)?;
    let mut lora_tr = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: args.rank,
            alpha,
            targets: parsed_targets,
            weight_decay: args.weight_decay,
            lora_plus_b_lr_ratio: args.lora_plus,
            optimizer_8bit: args.optim_8bit,
            seed: args.seed,
            ..CausalLoraConfig::default()
        },
    )?;
    let mut start_epoch = 0_usize;
    let mut ref_snap = None;
    if let Some(ref resume_dir) = args.resume {
        let meta = lora_tr.load_state(resume_dir)?;
        start_epoch = meta.epoch;
        writeln!(
            out,
            "  resumed GRPO state from step={} epoch={}",
            meta.step, meta.epoch
        )?;
    } else if let Some(ref init_dir) = args.init_adapter {
        lora_tr.load_peft(init_dir)?;
        ref_snap = Some(lora_tr.snapshot()?);
        writeln!(
            out,
            "  warm-started GRPO LoRA from `--init-adapter {}` (KL reference anchored to SFT \
             snapshot, 0 extra VRAM)",
            init_dir.display()
        )?;
    }

    let grpo_cfg = GenerativeGrpoConfig {
        group_size: args.group_size,
        kl_coef: args.kl_coef,
        ppo_epochs: args.ppo_epochs,
        advantage_mode: adv_mode,
        sampling: SamplingParams {
            max_new_tokens: args.max_new_tokens,
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            stop_token_ids: model.config().eos_token_ids.clone(),
        },
        seed: args.seed,
        ..GenerativeGrpoConfig::default()
    };
    let mut grpo = GenerativeGrpoTrainer::new(lora_tr, grpo_cfg)?;
    if let Some(snap) = ref_snap {
        grpo.set_ref_snapshot(Some(snap));
    }

    let eval_prompts = if let Some(ref ev) = args.eval_data {
        let ev_path = resolve_dataset_input(&ev.to_string_lossy())?;
        load_grpo_dataset(
            &ev_path,
            model.tokenizer(),
            model.chat_template(),
            args.max_prompt_len,
        )?
    } else if prompts.len() >= 10 {
        let val_n = (prompts.len() / 10).max(1);
        prompts.split_off(prompts.len() - val_n)
    } else {
        Vec::new()
    };

    writeln!(
        out,
        "tensa train grpo | device={} | train_prompts={} val_prompts={} | algo={adv_mode:?} G={} \
         max_new={} kl={:.3} | quant={quant_mode:?} | optim={}",
        backend.device_name(),
        prompts.len(),
        eval_prompts.len(),
        args.group_size,
        args.max_new_tokens,
        args.kl_coef,
        if args.optim_8bit {
            "AdamW-8bit"
        } else {
            "AdamW-FP32"
        },
    )?;

    let reward_verifier = match (&args.reward, &args.reward_cmd) {
        (Some(spec), _) => Some(RewardVerifier::from_spec(spec, args.reward_timeout_ms)?),
        (None, Some(cmd)) => Some(RewardVerifier::External(ExternalRewardVerifier::parse(
            cmd,
            args.reward_timeout_ms,
        )?)),
        (None, None) => None,
    };
    let total_steps = prompts.len().div_ceil(args.batch) * args.epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let mut order: Vec<usize> = (0..prompts.len()).collect();
    let t_start = Instant::now();
    let metrics_writer = MetricsWriter::create(&args.out).ok();
    let mut watchdog = RlCollapseMonitor::new(args.max_new_tokens);
    let mut initial_loss: Option<f64> = None;
    let mut last_loss = 0.0_f64;
    let mut best_val_reward: Option<f64> = None;
    let mut best_snap = None;
    let mut stale_epochs = 0_usize;

    for epoch in start_epoch..args.epochs {
        let mut rng = SplitMix64::new(args.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut order);
        for chunk in order.chunks(args.batch) {
            let prompt_slices: Vec<&[u32]> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.prompt_ids.as_slice())
                .collect();
            let prompt_texts: Vec<&str> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.prompt.as_str())
                .collect();
            let answers: Vec<&str> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.answer.as_str())
                .collect();
            let step_idx = usize::try_from(grpo.trainer().step()).unwrap_or(usize::MAX);
            let lr = cosine_lr(step_idx, total_steps, warmup_steps, args.lr);
            let tok_ref = Arc::clone(&model);
            let verifier_ref = reward_verifier.as_ref();
            let st = grpo.step_batch(&prompt_slices, lr, |pi, comp_ids| {
                let decoded = tok_ref
                    .tokenizer()
                    .decode(comp_ids, true)
                    .unwrap_or_default();
                let ans = answers.get(pi).copied().unwrap_or("");
                if let Some(v) = verifier_ref {
                    let p_txt = prompt_texts.get(pi).copied().unwrap_or("");
                    #[allow(clippy::cast_possible_truncation)]
                    match v.score(p_txt, &decoded, ans) {
                        Ok(r) => r as f32,
                        Err(err) => {
                            tracing::warn!(error = %err, "external reward verifier failed; using 0.0");
                            0.0
                        }
                    }
                } else {
                    score_grpo_completion(&decoded, ans)
                }
            })?;
            if initial_loss.is_none() {
                initial_loss = Some(st.mean_loss);
            }
            last_loss = st.mean_loss;
            let warnings = watchdog.check_grpo(st.mean_kl, st.mean_entropy, st.mean_completion_len);
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(st.optim.step, epoch + 1, "grpo");
                rec.nll = Some(st.mean_loss);
                rec.lr = Some(st.optim.lr);
                rec.grad_norm = Some(f64::from(st.optim.grad_norm));
                rec.reward_mean = Some(st.mean_reward);
                rec.kl = Some(st.mean_kl);
                rec.entropy = Some(st.mean_entropy);
                rec.mean_gen_len = Some(st.mean_completion_len);
                rec.warnings = warnings.clone();
                let _ = mw.append(&rec);
            }
            writeln!(
                out,
                "  [epoch {}/{} step {}] lr={:.2e} reward={:.3} len={:.1} loss={:.4} kl={:.4} \
                 ent={:.2} clip={:.1}% drift={:.5} gnorm={:.3}",
                epoch + 1,
                args.epochs,
                st.optim.step,
                st.optim.lr,
                st.mean_reward,
                st.mean_completion_len,
                st.mean_loss,
                st.mean_kl,
                st.mean_entropy,
                st.clip_fraction * 100.0,
                st.max_sample_train_diff,
                st.optim.grad_norm,
            )?;
            for w in &warnings {
                writeln!(out, "  [watchdog] {w}")?;
            }
            out.flush()?;
        }

        if !eval_prompts.is_empty() {
            let ev_slices: Vec<&[u32]> = eval_prompts
                .iter()
                .map(|p| p.prompt_ids.as_slice())
                .collect();
            let tok_ref = Arc::clone(&model);
            let verifier_ref = reward_verifier.as_ref();
            let ev = grpo.eval_prompts(&ev_slices, |pi, comp_ids| {
                let decoded = tok_ref
                    .tokenizer()
                    .decode(comp_ids, true)
                    .unwrap_or_default();
                let ans = eval_prompts.get(pi).map_or("", |p| p.answer.as_str());
                if let Some(v) = verifier_ref {
                    let p_txt = eval_prompts.get(pi).map_or("", |p| p.prompt.as_str());
                    let score_f64 = v.score(p_txt, &decoded, ans).unwrap_or(0.0);
                    #[allow(clippy::cast_possible_truncation)]
                    let score_f32 = score_f64 as f32;
                    score_f32
                } else {
                    score_grpo_completion(&decoded, ans)
                }
            })?;
            let improved = best_val_reward.is_none_or(|b| ev.mean_reward > b + 1e-4);
            if improved {
                best_val_reward = Some(ev.mean_reward);
                best_snap = Some(grpo.trainer().snapshot()?);
                stale_epochs = 0;
            } else {
                stale_epochs += 1;
            }
            let early_stop =
                args.early_stop_patience > 0 && stale_epochs >= args.early_stop_patience;
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(grpo.trainer().step(), epoch + 1, "eval");
                rec.reward_mean = Some(ev.mean_reward);
                let _ = mw.append(&rec);
            }
            writeln!(
                out,
                "  [val epoch {}/{}] val_reward={:.3} pass_rate={:.1}% ({}{})",
                epoch + 1,
                args.epochs,
                ev.mean_reward,
                ev.pass_rate * 100.0,
                if improved { "best" } else { "plateau" },
                if early_stop { ", early stop" } else { "" },
            )?;
            out.flush()?;
            if early_stop {
                break;
            }
        }
    }

    if let Some(ref snap) = best_snap {
        grpo.trainer_mut().restore_snapshot(snap)?;
    }

    if let Some(ref ckpt_dir) = args.checkpoint_dir {
        let _ = grpo
            .trainer()
            .save_state(ckpt_dir, args.epochs, 0, args.seed)?;
    }
    let digest = blake3::hash(args.data.to_string_lossy().as_bytes())
        .to_hex()
        .to_string();
    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    grpo.trainer().export_peft(&args.out, &digest)?;
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }
    let elapsed_s = t_start.elapsed().as_secs_f64();
    let _ = write_model_card(
        &args.out,
        &ModelCardSpec {
            mode: "grpo".to_owned(),
            base_model: args.model.clone(),
            quant: args.quant.clone(),
            rank: args.rank,
            alpha,
            epochs: args.epochs,
            steps: grpo.trainer().step(),
            lr: args.lr,
            train_examples: prompts.len(),
            val_examples: eval_prompts.len(),
            initial_loss: initial_loss.unwrap_or(last_loss),
            final_loss: last_loss,
            best_val_nll: None,
            elapsed_secs: elapsed_s,
            comparisons: Vec::new(),
        },
    );
    run_guard.succeed(&serde_json::json!({
        "steps": grpo.trainer().step(),
        "elapsedSec": elapsed_s,
    }));
    writeln!(
        out,
        "\nExported generative GRPO PEFT adapter to `{}` in {elapsed_s:.2}s total.",
        args.out.display(),
    )?;
    Ok(())
}

// ===========================================================================
// Stage C: Lightweight Recipes (`router`, `cartridge`) & SQLite Run History
// ===========================================================================

fn parse_router_candidates(raw: &[String]) -> Result<Vec<RouterSpec>> {
    if raw.len() < 2 {
        bail!("`tensa train router` requires at least 2 `--candidate name=cost` entries");
    }
    let mut specs = Vec::with_capacity(raw.len());
    for item in raw {
        let Some((name, cost_str)) = item.split_once('=') else {
            bail!("invalid --candidate `{item}`: expected `name=cost` (e.g. `fast-1.5b=0.1`)");
        };
        let name = name.trim();
        if name.is_empty() {
            bail!("candidate model name must not be empty");
        }
        let cost: f32 = cost_str
            .trim()
            .parse()
            .with_context(|| format!("invalid cost in --candidate `{item}`"))?;
        if !cost.is_finite() || cost < 0.0 {
            bail!("candidate cost must be finite and >= 0, got {cost}");
        }
        specs.push(RouterSpec {
            name: name.to_owned(),
            cost,
        });
    }
    Ok(specs)
}

#[allow(clippy::cast_precision_loss)]
fn run_train_router(args: TrainRouterArgs) -> Result<()> {
    let candidates = parse_router_candidates(&args.candidates)?;
    let quant_mode = parse_lm_quant(&args.quant, args.group_size)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let cfg_static = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
    let trunc = if args.truncate_layers == 0 {
        (cfg_static.num_hidden_layers / 2).max(1)
    } else {
        args.truncate_layers.min(cfg_static.num_hidden_layers)
    };

    if args.plan || args.plan_json {
        let plan = estimate_training_plan(
            &cfg_static,
            &TrainPlanRequest {
                mode: TrainPlanMode::Router,
                quant: quant_mode,
                rank: trunc,
                targets: Vec::new(),
                layer_range: None,
                optim_8bit: false,
                num_examples: count_jsonl_examples(&args.data).unwrap_or(1),
                epochs: args.epochs,
                batch_size: 1,
                micro_batch: 1,
                max_seq_len: args.max_seq_len,
                group_size: 1,
                cartridge_slots: 0,
                router_layers: trunc,
                local_vram_budget_bytes: probe_local_vram_budget_bytes(),
            },
        )?;
        let mut out = io::stdout().lock();
        if args.plan_json {
            writeln!(out, "{}", serde_json::to_string_pretty(&plan)?)?;
        } else {
            write!(out, "{}", plan.format_table())?;
        }
        return Ok(());
    }

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "router",
                "local",
                &args.model,
                &args.quant,
                trunc,
                &args.out,
                &serde_json::json!({ "candidates": candidates.len(), "truncateLayers": trunc }),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for router")?,
    );
    let mut out = io::stdout().lock();
    let t0 = Instant::now();
    let model = CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, quant_mode)?;
    let train_rows = load_router_jsonl(
        &args.data,
        model.tokenizer(),
        candidates.len(),
        args.max_seq_len,
    )?;
    let eval_rows = match &args.eval_data {
        Some(p) => Some(load_router_jsonl(
            p,
            model.tokenizer(),
            candidates.len(),
            args.max_seq_len,
        )?),
        None => None,
    };

    let train_slices: Vec<&[u32]> = train_rows.iter().map(|r| r.token_ids.as_slice()).collect();
    let train_feats = extract_truncated_hidden(&model, &train_slices, trunc)?;
    let train_scores: Vec<Vec<f32>> = train_rows.iter().map(|r| r.scores.clone()).collect();

    let (val_feats, val_scores) = match &eval_rows {
        Some(rows) => {
            let sl: Vec<&[u32]> = rows.iter().map(|r| r.token_ids.as_slice()).collect();
            let f = extract_truncated_hidden(&model, &sl, trunc)?;
            let sc: Vec<Vec<f32>> = rows.iter().map(|r| r.scores.clone()).collect();
            (Some(f), Some(sc))
        }
        None => (None, None),
    };

    let router = ModelRouter::fit(
        candidates,
        &train_feats,
        &train_scores,
        val_feats.as_deref(),
        val_scores.as_deref(),
        &ModelRouterConfig {
            truncate_layers: trunc,
            mlp_hidden: args.mlp_hidden,
            epochs: args.epochs,
            lr: args.lr,
            weight_decay: 1e-2,
            seed: args.seed,
        },
    )?;

    let eval_f = val_feats.as_deref().unwrap_or(&train_feats);
    let eval_s = val_scores.as_deref().unwrap_or(&train_scores);
    let metrics = router.evaluate(eval_f, eval_s, args.lambda)?;
    router.save(&args.out)?;
    let elapsed_s = t0.elapsed().as_secs_f64();

    run_guard.succeed(&serde_json::json!({
        "bceLoss": metrics.bce_loss,
        "ece": metrics.ece,
        "utilityTop1Acc": metrics.utility_top1_accuracy,
        "meanQuality": metrics.mean_quality,
        "meanCost": metrics.mean_cost,
        "elapsedSec": elapsed_s,
    }));

    writeln!(
        out,
        "tensa train router | device={} | depth={trunc}/{} | examples={} | temp={:.3}",
        backend.device_name(),
        model.config().num_hidden_layers,
        train_rows.len(),
        router.temperature,
    )?;
    writeln!(
        out,
        "  eval (lambda={:.2}): top1_utility_acc={:.2}% quality={:.4} (oracle={:.4}) cost={:.3} \
         bce={:.4} ece={:.4}",
        args.lambda,
        metrics.utility_top1_accuracy * 100.0,
        metrics.mean_quality,
        metrics.oracle_quality,
        metrics.mean_cost,
        metrics.bce_loss,
        metrics.ece,
    )?;
    writeln!(
        out,
        "\nExported calibrated Model Router to `{}` in {elapsed_s:.2}s.",
        args.out.display(),
    )?;
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn run_train_cartridge(args: TrainCartridgeArgs) -> Result<()> {
    if args.epochs == 0 || args.batch == 0 || args.slots == 0 {
        bail!("--epochs, --batch, and --slots must be >= 1");
    }
    let quant_mode = parse_lm_quant(&args.quant, args.group_size)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;

    if args.plan || args.plan_json {
        let cfg_static = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
        let plan = estimate_training_plan(
            &cfg_static,
            &TrainPlanRequest {
                mode: TrainPlanMode::Cartridge,
                quant: quant_mode,
                rank: args.slots,
                targets: Vec::new(),
                layer_range: None,
                optim_8bit: false,
                num_examples: count_jsonl_examples(&data_path).unwrap_or(1),
                epochs: args.epochs,
                batch_size: args.batch,
                micro_batch: 1,
                max_seq_len: args.max_seq_len,
                group_size: 1,
                cartridge_slots: args.slots,
                router_layers: 0,
                local_vram_budget_bytes: probe_local_vram_budget_bytes(),
            },
        )?;
        let mut out = io::stdout().lock();
        if args.plan_json {
            writeln!(out, "{}", serde_json::to_string_pretty(&plan)?)?;
        } else {
            write!(out, "{}", plan.format_table())?;
        }
        return Ok(());
    }

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "cartridge",
                "local",
                &args.model,
                &args.quant,
                args.slots,
                &args.out,
                &serde_json::json!({ "slots": args.slots }),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for cartridge")?,
    );
    let mut out = io::stdout().lock();
    let t0 = Instant::now();
    let model = Arc::new(CausalLmModel::load_with_quant(
        Arc::clone(&backend),
        &model_dir,
        quant_mode,
    )?);
    let eos = model.config().eos_token_ids.first().copied();
    let examples = load_sft_jsonl_with_template(
        &data_path,
        model.tokenizer(),
        model.chat_template(),
        eos,
        args.max_seq_len,
    )?;

    let mut trainer = CartridgeTrainer::new(
        Arc::clone(&model),
        CartridgeConfig {
            num_slots: args.slots,
            seed: args.seed,
            ..CartridgeConfig::default()
        },
    )?;
    writeln!(
        out,
        "tensa train cartridge | device={} | slots={} | artifact={:.1} KiB | examples={}",
        backend.device_name(),
        args.slots,
        trainer.artifact_bytes() as f64 / 1024.0,
        examples.len(),
    )?;

    let steps_per_epoch = examples.len().div_ceil(args.batch);
    let total_steps = steps_per_epoch * args.epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let mut order: Vec<usize> = (0..examples.len()).collect();
    let mut last_nll = 0.0_f64;

    for epoch in 0..args.epochs {
        let mut rng = SplitMix64::new(args.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut order);
        let mut ep_nll = 0.0_f64;
        let mut ep_sup = 0_usize;
        for chunk in order.chunks(args.batch) {
            let total_sup: usize = chunk
                .iter()
                .filter_map(|&i| examples.get(i))
                .map(|e| e.supervised_tokens())
                .sum();
            let inv_sup = 1.0_f32 / (total_sup.max(1) as f32);
            trainer.zero_grad();
            for &i in chunk {
                if let Some(ex) = examples.get(i) {
                    let st = trainer.forward_backward_sft(ex, inv_sup)?;
                    ep_nll += st.mean_loss * (st.supervised_tokens as f64);
                    ep_sup += st.supervised_tokens;
                }
            }
            let step_idx = usize::try_from(trainer.step()).unwrap_or(usize::MAX);
            let lr = cosine_lr(step_idx, total_steps, warmup_steps, args.lr);
            let (step, gnorm) = trainer.optim_step(lr)?;
            last_nll = ep_nll / (ep_sup.max(1) as f64);
            if step == 1 || step.is_multiple_of(5) || step as usize == total_steps {
                writeln!(
                    out,
                    "  [epoch {}/{} step {step}] lr={lr:.2e} nll={last_nll:.4} ppl={:.2} \
                     gnorm={gnorm:.3}",
                    epoch + 1,
                    args.epochs,
                    last_nll.exp(),
                )?;
                out.flush()?;
            }
        }
    }

    let digest = blake3::hash(args.data.to_string_lossy().as_bytes())
        .to_hex()
        .to_string();
    trainer.export(&args.out, &digest)?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    run_guard.succeed(&serde_json::json!({
        "finalNll": last_nll,
        "artifactBytes": trainer.artifact_bytes(),
        "elapsedSec": elapsed_s,
    }));
    writeln!(
        out,
        "\nExported Context Cartridge ({:.1} KiB) to `{}` in {elapsed_s:.2}s.",
        trainer.artifact_bytes() as f64 / 1024.0,
        args.out.display(),
    )?;
    Ok(())
}

fn run_train_merge(args: TrainMergeArgs) -> Result<()> {
    let base_dir = resolve_causal_lm_dir(&args.model)?;
    let t0 = Instant::now();
    let report = merge_peft_to_safetensors(&base_dir, &args.adapter, &args.out)?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Merged PEFT LoRA adapter into `{}` in {elapsed_s:.2}s:",
        args.out.display()
    )?;
    writeln!(out, "  shards      : {}", report.shards_written)?;
    writeln!(
        out,
        "  projections : {} fused (rank={}, scale={:.3})",
        report.fused_projections, report.rank, report.scale
    )?;
    writeln!(
        out,
        "  tensors     : {} ({:.2} MiB written)",
        report.total_tensors,
        report.total_bytes as f64 / MIB_F64
    )?;
    Ok(())
}

/// Options for local Causal LM chat (`tensa chat --lm-model ...`).
#[derive(Debug)]
pub struct LocalLmChatOptions {
    /// Local HF model directory or preset (`deepseek-r1-1.5b`, `qwen3-0.6b`, etc.).
    pub model: String,
    /// Base quantization (`q4`, `q8`, or `bf16`).
    pub quant: String,
    /// Optional PEFT LoRA adapter directory.
    pub adapter: Option<PathBuf>,
    /// Optional Context Cartridge directory.
    pub cartridge: Option<PathBuf>,
    /// Optional system prompt.
    pub system: Option<String>,
    /// Maximum newly generated tokens per turn.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` = greedy).
    pub temperature: f32,
    /// Optional one-shot prompt (enters interactive REPL when `None`).
    pub prompt: Option<String>,
}

/// Runs local Causal LM inference directly on the GPU with optional PEFT LoRA adapter and
/// Context Cartridge soft prefix (zero server required).
#[allow(clippy::disallowed_methods)]
pub fn run_local_lm_chat(opts: LocalLmChatOptions) -> Result<()> {
    let model_dir = resolve_causal_lm_dir(&opts.model)?;
    let quant_mode = parse_lm_quant(&opts.quant, 64)?;
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for local chat")?,
    );
    let model = Arc::new(CausalLmModel::load_with_quant(
        backend, &model_dir, quant_mode,
    )?);
    let mut engine = CausalLmInferenceEngine::new(model, 512)?;
    let mut stderr = io::stderr();
    let adapter_name = if let Some(ref dir) = opts.adapter {
        let info = engine.register_adapter("cli", dir)?;
        writeln!(
            stderr,
            "[tensa] loaded PEFT adapter (rank={}, alpha={}, {} projections, {:.2} MiB)",
            info.rank,
            info.alpha,
            info.num_projections,
            info.memory_bytes as f64 / MIB_F64
        )?;
        Some("cli")
    } else {
        None
    };
    let cartridge_name = if let Some(ref dir) = opts.cartridge {
        let info = engine.register_cartridge("cli", dir)?;
        writeln!(
            stderr,
            "[tensa] loaded Context Cartridge ({} slots x {}, {:.1} KiB)",
            info.num_slots,
            info.hidden_size,
            info.memory_bytes as f64 / 1024.0
        )?;
        Some("cli")
    } else {
        None
    };

    let params = SamplingParams {
        max_new_tokens: opts.max_tokens.clamp(1, 4096),
        temperature: opts.temperature,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: engine.model().config().eos_token_ids.clone(),
    };

    let mut history: Vec<ChatMessage> = Vec::new();
    let effective_system = opts.system.or_else(|| {
        opts.adapter.as_deref().and_then(|dir| {
            let (_, sys) = read_peft_adapter_metadata(dir);
            if let Some(ref s) = sys {
                let _ = writeln!(
                    stderr,
                    "[tensa] using adapter system prompt ({} chars)",
                    s.chars().count()
                );
            }
            sys
        })
    });
    if let Some(sys) = effective_system {
        history.push(ChatMessage {
            role: "system".to_owned(),
            content: sys,
        });
    }

    if let Some(prompt) = opts.prompt {
        history.push(ChatMessage {
            role: "user".to_owned(),
            content: prompt,
        });
        let prompt_ids = engine.encode_chat_prompt(&history)?;
        let mut stdout = io::stdout().lock();
        let _ = engine.generate_stream(
            &prompt_ids,
            &params,
            adapter_name,
            cartridge_name,
            42,
            |_tid, delta| {
                let _ = write!(stdout, "{delta}");
                let _ = stdout.flush();
                true
            },
        )?;
        writeln!(stdout)?;
        return Ok(());
    }

    writeln!(
        stderr,
        "[tensa] interactive local chat on `{}` (quant={:?}); type `/quit` to exit.",
        opts.model, quant_mode
    )?;
    let stdin = io::stdin();
    let mut turn_seed = 42_u64;
    loop {
        {
            let mut stdout = io::stdout().lock();
            write!(stdout, "\n> ")?;
            stdout.flush()?;
        }
        let mut line = String::new();
        let n = stdin.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/quit" | "/exit") {
            break;
        }
        history.push(ChatMessage {
            role: "user".to_owned(),
            content: trimmed.to_owned(),
        });
        let prompt_ids = engine.encode_chat_prompt(&history)?;
        let mut reply = String::new();
        {
            let mut stdout = io::stdout().lock();
            let _ = engine.generate_stream(
                &prompt_ids,
                &params,
                adapter_name,
                cartridge_name,
                turn_seed,
                |_tid, delta| {
                    reply.push_str(delta);
                    let _ = write!(stdout, "{delta}");
                    let _ = stdout.flush();
                    true
                },
            )?;
            writeln!(stdout)?;
        }
        history.push(ChatMessage {
            role: "assistant".to_owned(),
            content: reply,
        });
        turn_seed = turn_seed.wrapping_add(1);
    }
    Ok(())
}

/// Runs a trained truncated-depth [`ModelRouter`] directly from the CLI (`tensa route`).
pub fn run_route(
    model_spec: &str,
    router_dir: &Path,
    quant: &str,
    lambda: f32,
    json_output: bool,
    prompt: &str,
) -> Result<()> {
    if !lambda.is_finite() || lambda < 0.0 {
        bail!("--lambda must be finite and >= 0.0");
    }
    let model_dir = resolve_causal_lm_dir(model_spec)?;
    let quant_mode = parse_lm_quant(quant, 64)?;
    let router = ModelRouter::load(router_dir)?;
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for routing")?,
    );
    let model = Arc::new(CausalLmModel::load_with_quant(
        backend, &model_dir, quant_mode,
    )?);
    let t0 = Instant::now();
    let enc = model
        .tokenizer()
        .encode(prompt, true)
        .map_err(|e| anyhow::anyhow!("tokenizer error: {e}"))?;
    let ids = enc.get_ids();
    if ids.is_empty() {
        bail!("prompt tokenized to 0 tokens");
    }
    let feats = extract_truncated_hidden(&model, &[ids], router.truncate_layers)?;
    let feat = feats
        .first()
        .context("router hidden extractor returned empty output")?;
    let pred = router.route(feat, lambda)?;
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut out = io::stdout().lock();
    if json_output {
        writeln!(
            out,
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "selectedModel": pred.selected_model,
                "selectedIndex": pred.selected_index,
                "probabilities": pred.probabilities,
                "utilities": pred.utilities,
                "truncateLayers": router.truncate_layers,
                "lambda": lambda,
                "latencyMs": latency_ms,
            }))?
        )?;
        return Ok(());
    }
    writeln!(
        out,
        "Selected: {} (truncate={} layers, lambda={:.3}, {:.2} ms)",
        pred.selected_model, router.truncate_layers, lambda, latency_ms
    )?;
    for (i, spec) in router.models.iter().enumerate() {
        let marker = if i == pred.selected_index { "*" } else { " " };
        writeln!(
            out,
            "  {marker} {:<24} prob={:.4}  cost={:.3}  utility={:+.4}",
            spec.name,
            pred.probabilities.get(i).copied().unwrap_or(0.0),
            spec.cost,
            pred.utilities.get(i).copied().unwrap_or(0.0),
        )?;
    }
    Ok(())
}

#[cfg(feature = "asr")]
#[derive(Debug, serde::Deserialize)]
struct AsrPairRecord {
    audio: String,
    text: String,
}

#[cfg(feature = "asr")]
#[allow(clippy::disallowed_methods)]
fn run_train_asr(args: TrainAsrArgs) -> Result<()> {
    use std::str::FromStr as _;

    use cohere_transcribe::{
        AsrLoraConfig, AsrLoraTrainer, EngineConfig, Language, Precision, TranscribeEngine,
        TranscriptMode,
    };

    let lang = Language::from_str(&args.language)
        .map_err(|e| anyhow::anyhow!("invalid --language `{}`: {e}", args.language))?;
    let mode = match args.mode.trim().to_ascii_lowercase().as_str() {
        "verbatim" => TranscriptMode::Verbatim,
        "clean" => TranscriptMode::Clean,
        other => bail!("invalid --mode `{other}` (expected `verbatim` or `clean`)"),
    };
    let precision = match args.precision.trim().to_ascii_lowercase().as_str() {
        "bf16" => Precision::Bf16,
        "q8" => Precision::Q8,
        "q4" => Precision::Q4,
        other => bail!("invalid --precision `{other}` (expected `bf16`, `q8`, or `q4`)"),
    };

    let raw = std::fs::read_to_string(&args.data)
        .with_context(|| format!("failed to read `{}`", args.data.display()))?;
    let base_dir = args.data.parent().unwrap_or_else(|| Path::new("."));
    let mut pairs = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: AsrPairRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL at line {}", idx + 1))?;
        let audio_path = {
            let p = PathBuf::from(&rec.audio);
            if p.is_absolute() { p } else { base_dir.join(p) }
        };
        pairs.push((audio_path, rec.text));
    }
    if pairs.is_empty() {
        bail!(
            "ASR training JSONL `{}` contains 0 rows",
            args.data.display()
        );
    }

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "asr",
                "local",
                &args.model,
                &args.precision,
                args.rank,
                &args.out,
                &serde_json::json!({
                    "language": args.language,
                    "mode": args.mode,
                    "kl_coef": args.kl_coef,
                    "epochs": args.epochs,
                }),
            )
        },
    );

    let t0 = Instant::now();
    let cfg = EngineConfig::default()
        .with_model(args.model.clone())
        .with_precision(precision)
        .with_progress(true);
    let direct = PathBuf::from(&args.model);
    let mut engine = if direct.is_dir() && direct.join("config.json").is_file() {
        TranscribeEngine::from_local(&direct, cfg)?
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("failed to start async runtime for ASR model resolution")?;
        rt.block_on(TranscribeEngine::from_pretrained(cfg))?
    };

    let mut samples = Vec::with_capacity(pairs.len());
    let mut total_tokens = 0_usize;
    for (audio_path, text) in &pairs {
        let sample = engine.extract_training_sample(audio_path, text, lang, mode)?;
        total_tokens += sample.num_tokens();
        samples.push(sample);
    }
    let cache_ms = t0.elapsed().as_secs_f64() * 1000.0;

    #[allow(clippy::cast_precision_loss)]
    let lora_cfg = AsrLoraConfig {
        rank: args.rank,
        alpha: args.alpha.unwrap_or((args.rank * 2) as f32),
        lr: args.lr,
        weight_decay: args.weight_decay,
        kl_coef: args.kl_coef,
        epochs: args.epochs,
        max_grad_norm: 1.0,
        seed: args.seed,
    };
    let (hidden_size, vocab_size) = engine.decoder_dims();
    let mut trainer = AsrLoraTrainer::new(hidden_size, vocab_size, lora_cfg)?;
    let t_fit = Instant::now();
    let history = trainer.fit(&samples)?;
    let fit_ms = t_fit.elapsed().as_secs_f64() * 1000.0;
    let info = trainer.export_adapter(&args.out, engine.model_id())?;
    let first = history.first();
    let last = history.last();
    run_guard.succeed(&serde_json::json!({
        "samples": samples.len(),
        "tokens": total_tokens,
        "final_ce_loss": last.map(|m| m.ce_loss),
        "final_kl_loss": last.map(|m| m.kl_loss),
        "final_token_accuracy": last.map(|m| m.token_accuracy),
        "adapter_blake3": info.adapter_blake3,
    }));

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "ASR LoRA trained: {} samples ({total_tokens} tokens), cache={cache_ms:.1} ms, \
         train={fit_ms:.1} ms, r={}, alpha={:.1}, kl_coef={:.3}",
        samples.len(),
        info.rank,
        info.alpha,
        args.kl_coef,
    )?;
    if let (Some(f), Some(l)) = (first, last) {
        writeln!(
            out,
            "  ce_loss: {:.4} -> {:.4} | kl_loss: {:.4} -> {:.4} | token_acc: {:.1}% -> {:.1}%",
            f.ce_loss,
            l.ce_loss,
            f.kl_loss,
            l.kl_loss,
            f.token_accuracy * 100.0,
            l.token_accuracy * 100.0,
        )?;
    }
    writeln!(
        out,
        "Exported BLAKE3-verified ASR LoRA ({}) to {} — deploy with `tensa serve --asr-lora {}`",
        &info.adapter_blake3[..16],
        args.out.display(),
        args.out.display(),
    )?;
    Ok(())
}

#[cfg(not(feature = "asr"))]
fn run_train_asr(_args: TrainAsrArgs) -> Result<()> {
    bail!("`tensa train asr` requires the `asr` Cargo feature")
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[allow(clippy::disallowed_methods, clippy::print_stdout, clippy::print_stderr)]
fn run_train_tts(args: TrainTtsArgs) -> Result<()> {
    #[cfg(target_os = "macos")]
    if !args.pack_kokoro_mel_pairs.is_empty() {
        let home = dirs::home_dir().context("missing HOME dir")?;
        let kokoro_p = args
            .kokoro_model
            .clone()
            .unwrap_or_else(|| home.join(".cache/tensa/models/kokoro-v1_1-zh/model.safetensors"));
        let voices_p = args.voices.clone().unwrap_or_else(|| {
            home.join(".cache/tensa/models/kokoro-v1_1-zh/voices_zm.safetensors")
        });
        let vocos_p = args
            .vocos24k
            .clone()
            .unwrap_or_else(|| home.join(".cache/tensa/models/vocos-mel-24khz/model.safetensors"));
        let mut inputs = Vec::with_capacity(args.pack_kokoro_mel_pairs.len());
        for spec in &args.pack_kokoro_mel_pairs {
            if let Some((p, d)) = spec.rsplit_once(':')
                && let Ok(dom) = d.parse::<u32>()
            {
                inputs.push((PathBuf::from(p), dom));
            } else {
                inputs.push((PathBuf::from(spec), 0));
            }
        }
        tensa_audio_train::mel_adapter::pack_kokoro_mel_pairs_default(
            &kokoro_p,
            &voices_p,
            &args.anchor_voice,
            &vocos_p,
            &inputs,
            &args.out,
            0.35,
            &mut |line| eprintln!("{line}"),
        )?;
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    if let Some(pairs_p) = &args.train_mel_adapter {
        let cfg = tensa_audio_train::mel_adapter::MelAdapterTrainConfig {
            pairs_data: pairs_p.clone(),
            out_dir: args.out.clone(),
            steps: args.s2_steps,
            batch_size: args.bs_ac,
            seg_frames: 256,
            lr: args.adapter_lr,
            studio_prob: 0.45,
            log_every: args.log,
            save_every: args.eval_every,
            seed: args.seed,
        };
        tensa_audio_train::mel_adapter::run_mel_adapter_training_default(&cfg, &mut |line| {
            eprintln!("{line}")
        })?;
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    if let Some(eval_json) = &args.eval_mel_adapter {
        #[derive(serde::Deserialize)]
        struct Ev {
            name: String,
            ids: Vec<i32>,
        }
        #[derive(serde::Deserialize)]
        struct Ms {
            mel_mean: f32,
            mel_std: f32,
        }
        let home = dirs::home_dir().context("missing HOME dir")?;
        let kokoro_p = args
            .kokoro_model
            .clone()
            .unwrap_or_else(|| home.join(".cache/tensa/models/kokoro-v1_1-zh/model.safetensors"));
        let voices_p = args.voices.clone().unwrap_or_else(|| {
            home.join(".cache/tensa/models/kokoro-v1_1-zh/voices_zm.safetensors")
        });
        let vocos_p = args
            .vocos24k
            .clone()
            .unwrap_or_else(|| home.join(".cache/tensa/models/vocos-mel-24khz/model.safetensors"));
        let ad_p = args
            .ac_ckpt
            .as_ref()
            .context("--ac-ckpt (adapter checkpoint) is required for --eval-mel-adapter")?;
        let ms_p = args.mel_stats.clone().unwrap_or_else(|| {
            ad_p.parent()
                .unwrap_or_else(|| Path::new("."))
                .join("mel_stats.json")
        });
        let ms: Ms = serde_json::from_str(&std::fs::read_to_string(&ms_p)?)?;
        let evs: Vec<Ev> = serde_json::from_str(&std::fs::read_to_string(eval_json)?)?;
        let pairs: Vec<(String, Vec<i32>)> = evs.into_iter().map(|e| (e.name, e.ids)).collect();
        tensa_audio_train::mel_adapter::synthesize_kokoro_mel_adapter_batch_default(
            &kokoro_p,
            &voices_p,
            &args.anchor_voice,
            ad_p,
            &vocos_p,
            ms.mel_mean,
            ms.mel_std,
            &pairs,
            args.infer_domain,
            args.speed,
            args.adapter_alpha,
            &args.out,
            &mut |line| eprintln!("{line}"),
        )?;
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    if !args.pack_kdat_mel256.is_empty() {
        let vocos_p = args
            .vocos24k
            .or_else(|| {
                dirs::home_dir()
                    .map(|h| h.join(".cache/tensa/models/vocos-mel-24khz/model.safetensors"))
            })
            .context("missing vocos-mel-24khz/model.safetensors")?;
        let mut inputs = Vec::with_capacity(args.pack_kdat_mel256.len());
        for spec in &args.pack_kdat_mel256 {
            if let Some((p, d)) = spec.rsplit_once(':')
                && let Ok(dom) = d.parse::<u32>()
            {
                inputs.push((PathBuf::from(p), dom));
            } else {
                inputs.push((PathBuf::from(spec), 0));
            }
        }
        tensa_audio_train::vocos24k::pack_kdat_to_mel256_default(
            &vocos_p,
            &inputs,
            &args.out,
            &mut |line| eprintln!("{line}"),
        )?;
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    if let Some(eval_json) = &args.v3_eval_json {
        #[derive(serde::Deserialize)]
        struct Ev {
            name: String,
            ids: Vec<u32>,
        }
        #[derive(serde::Deserialize)]
        struct Ms {
            mel_mean: f32,
            mel_std: f32,
        }
        let vocos_p = args
            .vocos24k
            .or_else(|| {
                dirs::home_dir()
                    .map(|h| h.join(".cache/tensa/models/vocos-mel-24khz/model.safetensors"))
            })
            .context("missing vocos-mel-24khz/model.safetensors")?;
        let ac_p = args
            .ac_ckpt
            .as_ref()
            .context("--ac-ckpt is required for --v3-eval-json")?;
        let ms_p = args.mel_stats.clone().unwrap_or_else(|| {
            ac_p.parent()
                .unwrap_or_else(|| Path::new("."))
                .join("mel_stats.json")
        });
        let ms: Ms = serde_json::from_str(&std::fs::read_to_string(&ms_p)?)?;
        let evs: Vec<Ev> = serde_json::from_str(&std::fs::read_to_string(eval_json)?)?;
        let pairs: Vec<(String, Vec<u32>)> = evs.into_iter().map(|e| (e.name, e.ids)).collect();
        tensa_audio_train::vocos24k::synthesize_cfm100_vocos24k_batch_default(
            ac_p,
            &vocos_p,
            ms.mel_mean,
            ms.mel_std,
            &pairs,
            args.infer_domain,
            args.cfm_steps,
            args.cfm_temp,
            args.cfm_cfg,
            args.speed,
            &args.out,
            &mut |line| eprintln!("{line}"),
        )?;
        return Ok(());
    }
    if let Some(raw_ids) = args.infer_ids {
        let ids: Vec<u32> = raw_ids
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("invalid --infer-ids (expected comma-separated u32 phoneme IDs)")?;
        let out_wav = args
            .infer_out
            .unwrap_or_else(|| args.out.join("sample_tensa.wav"));
        let (n_samples, dt) = if args.v2_infer {
            let ac_p = args
                .ac_ckpt
                .unwrap_or_else(|| args.out.join("tierc_v2_ac_final.safetensors"));
            let voc_p = args
                .voc_ckpt
                .unwrap_or_else(|| args.out.join("tierc_v2_voc_final.safetensors"));
            tensa_audio_train::synthesize_v2_wav_default(
                &ac_p,
                &voc_p,
                &ids,
                args.infer_domain,
                &out_wav,
            )
            .context("Tier-C v2 native GPU synthesis failed")?
        } else {
            tensa_audio_train::synthesize_tierc_wav_default(
                &args.out,
                &ids,
                args.infer_domain,
                &out_wav,
            )
            .context("Tier-C native GPU synthesis failed")?
        };
        let dur_s = n_samples as f64 / tensa_audio_train::SR as f64;
        println!(
            "Synthesized {dur_s:.2}s ({n_samples} samples @ 24kHz) in {:.1}ms ({:.1}x RT) -> {}",
            dt * 1e3,
            dur_s / dt.max(1e-6),
            out_wav.display()
        );
        return Ok(());
    }

    let synth_data = args
        .synth_data
        .context("--synth-data <path.tcdat> is required for training")?;
    let studio_data = args
        .studio_data
        .context("--studio-data <path.tcdat> is required for training")?;
    if args.v2_voc {
        let cfg = tensa_audio_train::NsfVocTrainConfig {
            synth_data,
            studio_data,
            out_dir: args.out.clone(),
            s1_steps: args.s1_steps,
            s1_ft_steps: args.s1_ft_steps,
            bs_voc: args.bs_voc,
            seg_frames: 48,
            log_every: args.log,
            eval_every: args.eval_every,
            seed: args.seed,
            mixed_precision: !args.fp32,
            resume_voc: args.resume_vocos,
        };
        tensa_audio_train::run_nsf_voc_training_default(&cfg, &mut |line| {
            eprintln!("{line}");
        })
        .context("Tier-C v2 NSF-ISTFTNet-Mini training failed")?;
        println!(
            "Tier-C v2 NSF-ISTFTNet-Mini training complete -> {}",
            args.out.display()
        );
        return Ok(());
    }
    if args.v2_ac {
        let is_mel256 = synth_data
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e == "mel256");
        let cfg = tensa_audio_train::AcousticCfmTrainConfig {
            synth_data,
            studio_data,
            out_dir: args.out.clone(),
            voc_ckpt: args.voc_ckpt,
            s2_steps: args.s2_steps,
            bs_ac: args.bs_ac,
            log_every: args.log,
            eval_every: args.eval_every,
            seed: args.seed,
            resume_ac: args.resume_acoustic,
        };
        if is_mel256 {
            tensa_audio_train::run_acoustic_cfm_mel256_training_default(&cfg, &mut |line| {
                eprintln!("{line}");
            })
            .context("Tier-C v3 AcousticCfm-100 (mel256) training failed")?;
        } else {
            tensa_audio_train::run_acoustic_cfm_training_default(&cfg, &mut |line| {
                eprintln!("{line}");
            })
            .context("Tier-C v2 AcousticCfm training failed")?;
        }
        println!(
            "Tier-C AcousticCfm training complete -> {}",
            args.out.display()
        );
        return Ok(());
    }
    let cfg = tensa_audio_train::TierCTrainConfig {
        synth_data,
        studio_data,
        out_dir: args.out.clone(),
        s1_steps: args.s1_steps,
        s1_ft_steps: args.s1_ft_steps,
        s2_steps: args.s2_steps,
        s3_steps: args.s3_steps,
        bs_voc: args.bs_voc,
        bs_ac: args.bs_ac,
        log_every: args.log,
        seed: args.seed,
        mixed_precision: !args.fp32,
        resume_vocos: args.resume_vocos,
        resume_acoustic: args.resume_acoustic,
        ..tensa_audio_train::TierCTrainConfig::default()
    };
    let report = tensa_audio_train::run_tierc_training_default(&cfg, &mut |line| {
        eprintln!("{line}");
    })
    .context("Tier-C native GPU training failed")?;
    println!(
        "Tier-C training complete ({:.2}M ac + {:.2}M voc + {:.2}M disc). Report -> {}",
        report.acoustic_params as f64 / 1e6,
        report.vocos_params as f64 / 1e6,
        report.disc_params as f64 / 1e6,
        args.out.join("tensa_tierc_report.json").display()
    );
    Ok(())
}

#[cfg(not(any(target_os = "macos", feature = "cuda")))]
fn run_train_tts(_args: TrainTtsArgs) -> Result<()> {
    bail!("`tensa train tts` requires Apple Metal (macOS) or `--features cuda`")
}

#[allow(clippy::cast_precision_loss)]
fn maybe_push_to_hub(
    repo_opt: Option<&str>,
    source_path: &Path,
    is_dataset: bool,
    private: bool,
    commit_message: &str,
) -> Result<()> {
    let Some(repo_id) = repo_opt else {
        return Ok(());
    };
    let token = require_hf_token("HF_TOKEN")?;
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());
    let report = push_to_hf_hub_blocking(&PushHubOptions {
        source_path: source_path.to_path_buf(),
        repo_id: repo_id.to_owned(),
        is_dataset,
        private,
        commit_message: commit_message.to_owned(),
        endpoint,
        token,
    })?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Pushed to Hugging Face Hub ({} regular + {} LFS, {:.2} MiB) -> {}",
        report.regular_files,
        report.lfs_files,
        report.total_bytes as f64 / MIB_F64,
        report.repo_url,
    )?;
    if let Some(url) = report.commit_url {
        writeln!(out, "  commit: {url}")?;
    }
    Ok(())
}

#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
fn run_train_auto(args: TrainAutoArgs) -> Result<()> {
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let kind = detect_dataset_kind(&data_path)?;
    let vram_budget = probe_local_vram_budget_bytes();
    let approx_rows = count_jsonl_examples(&data_path).unwrap_or(32).max(1);
    let mut plan = derive_auto_sft_config(approx_rows, vram_budget, 0);
    if let Some(ep) = args.epochs {
        plan.epochs = ep.max(1);
    }
    if let Some(r) = args.rank {
        plan.rank = r.clamp(1, 1024);
        #[allow(clippy::cast_precision_loss)]
        {
            plan.alpha = (plan.rank * 2) as f32;
        }
    }
    if let Some(msl) = args.max_seq_len {
        plan.max_seq_len = msl.max(16);
    }
    let chosen_model = args.model.clone().unwrap_or_else(|| match kind {
        DetectedDatasetKind::Asr => "nano".to_owned(),
        _ => plan.recommended_model.clone(),
    });

    {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "tensa train auto | detected={kind:?} | model={chosen_model} | data={}",
            data_path.display()
        )?;
        writeln!(out, "  plan: {}", plan.rationale)?;
    }

    if args.dry_run {
        return Ok(());
    }

    let push_repo = args.push_to_hub.clone();
    let push_private = args.private;
    let out_dir_for_push = args.out.clone();

    match kind {
        DetectedDatasetKind::Asr => {
            run_train_asr(TrainAsrArgs {
                model: chosen_model.clone(),
                data: data_path,
                out: args.out,
                language: "en".to_owned(),
                mode: "verbatim".to_owned(),
                precision: "bf16".to_owned(),
                rank: args.rank.unwrap_or(16),
                alpha: None,
                kl_coef: 0.1,
                epochs: args.epochs.unwrap_or(30),
                lr: 3e-3,
                weight_decay: 1e-2,
                seed: args.seed,
            })?;
            return maybe_push_to_hub(
                push_repo.as_deref(),
                &out_dir_for_push,
                false,
                push_private,
                &format!("Upload tensa ASR LoRA adapter ({chosen_model})"),
            );
        }
        DetectedDatasetKind::Dpo => {
            run_train_dpo(TrainDpoArgs {
                model: chosen_model.clone(),
                data: data_path,
                eval_data: args.eval_data,
                out: args.out,
                quant: "q4".to_owned(),
                group_size: 64,
                rank: plan.rank,
                alpha: Some(plan.alpha),
                lora_plus: plan.lora_plus,
                targets: args.targets,
                early_stop_patience: 2,
                optim_8bit: plan.optim_8bit,
                beta: 0.1,
                epochs: plan.epochs,
                batch: plan.batch_size,
                max_seq_len: plan.max_seq_len,
                lr: plan.lr,
                weight_decay: 1e-2,
                max_examples: None,
                seed: args.seed,
                checkpoint_dir: args.checkpoint_dir,
                resume: args.resume,
                init_adapter: args.init_adapter,
                system: args.system,
                plan: false,
                plan_json: false,
            })?;
            return maybe_push_to_hub(
                push_repo.as_deref(),
                &out_dir_for_push,
                false,
                push_private,
                &format!("Upload tensa DPO adapter ({chosen_model})"),
            );
        }
        DetectedDatasetKind::Grpo => {
            run_train_grpo(TrainGrpoArgs {
                model: chosen_model.clone(),
                data: data_path,
                eval_data: args.eval_data,
                out: args.out,
                quant: "q4".to_owned(),
                group_size: 4,
                group_size_quant: 64,
                rank: plan.rank,
                alpha: Some(plan.alpha),
                lora_plus: plan.lora_plus,
                targets: args.targets,
                early_stop_patience: 2,
                optim_8bit: plan.optim_8bit,
                algo: "rloo".to_owned(),
                max_new_tokens: 64,
                max_prompt_len: 256,
                temperature: 0.9,
                top_k: 0,
                top_p: 0.95,
                kl_coef: 0.04,
                ppo_epochs: 1,
                epochs: plan.epochs,
                batch: plan.batch_size.min(2),
                lr: 1.5e-4,
                weight_decay: 1e-2,
                max_examples: None,
                reward: Some(args.reward.unwrap_or_else(|| "exact".to_owned())),
                reward_cmd: None,
                reward_timeout_ms: 5000,
                seed: args.seed,
                checkpoint_dir: args.checkpoint_dir,
                resume: args.resume,
                init_adapter: args.init_adapter,
                system: args.system,
                plan: false,
                plan_json: false,
            })?;
            return maybe_push_to_hub(
                push_repo.as_deref(),
                &out_dir_for_push,
                false,
                push_private,
                &format!("Upload tensa GRPO adapter ({chosen_model})"),
            );
        }
        DetectedDatasetKind::TextCorpus if is_markdown_docs_dir(&data_path) => {
            run_train_cartridge(TrainCartridgeArgs {
                model: chosen_model.clone(),
                data: data_path,
                out: args.out,
                slots: 16,
                quant: "q4".to_owned(),
                group_size: 64,
                epochs: plan.epochs.max(4),
                batch: plan.batch_size,
                max_seq_len: plan.max_seq_len,
                lr: 2e-2,
                seed: args.seed,
                plan: false,
                plan_json: false,
            })?;
            return maybe_push_to_hub(
                push_repo.as_deref(),
                &out_dir_for_push,
                false,
                push_private,
                &format!("Upload tensa Context Cartridge ({chosen_model})"),
            );
        }
        DetectedDatasetKind::Sft | DetectedDatasetKind::TextCorpus => {}
    }

    let model_dir = resolve_causal_lm_dir(&chosen_model)?;
    let cfg_peek = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
    let mut refined = derive_auto_sft_config(approx_rows, vram_budget, cfg_peek.hidden_size);
    if let Some(ep) = args.epochs {
        refined.epochs = ep.max(1);
    }
    if let Some(r) = args.rank {
        refined.rank = r.clamp(1, 1024);
        #[allow(clippy::cast_precision_loss)]
        {
            refined.alpha = (refined.rank * 2) as f32;
        }
    }
    if let Some(msl) = args.max_seq_len {
        refined.max_seq_len = msl.max(16);
    } else if let Some((auto_msl, p95)) =
        estimate_auto_max_seq_len(&data_path, &model_dir, vram_budget)
    {
        refined.max_seq_len = auto_msl;
        let mut out = io::stdout().lock();
        let _ = writeln!(
            out,
            "  auto max_seq_len={auto_msl} (sampled dataset p95={p95} tok)"
        );
    }

    let quant_str = match refined.quant {
        LmQuantMode::Bf16 => "bf16",
        LmQuantMode::Q8 { .. } => "q8",
        LmQuantMode::Q4 { .. } => "q4",
    };
    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "auto_sft",
                "local",
                &chosen_model,
                quant_str,
                refined.rank,
                &args.out,
                &serde_json::json!({ "rationale": refined.rationale }),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for auto SFT")?,
    );
    let model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, refined.quant)?
            .with_system_prompt(args.system.as_deref()),
    );
    let eos = model.config().eos_token_ids.first().copied();
    let tok_hash = compute_tokenizer_fingerprint(&model_dir);
    let (tok_ds, cache_path, cache_hit) = load_or_build_tokenized_dataset(
        &data_path,
        &default_tok_cache_dir(),
        model.tokenizer(),
        &tok_hash,
        model.chat_template(),
        &tok_hash,
        eos,
        refined.max_seq_len,
    )?;
    {
        let meta = tok_ds.meta();
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "  tok_cache ({}) : {} examples | {} tok (p50={} p95={} max={}) | {}",
            if cache_hit { "mmap hit" } else { "built+mmap" },
            meta.num_examples,
            meta.total_tokens,
            meta.p50_len,
            meta.p95_len,
            meta.max_len,
            cache_path.display(),
        )?;
    }
    let eval_examples = match args.eval_data {
        Some(ref ev) => {
            let ev_path = resolve_dataset_input(&ev.to_string_lossy())?;
            Some(load_sft_jsonl_with_template(
                &ev_path,
                model.tokenizer(),
                model.chat_template(),
                eos,
                refined.max_seq_len,
            )?)
        }
        None => None,
    };
    let mut job_cfg = SftJobConfig::from_auto_plan(&refined, args.out.clone());
    job_cfg.seed = args.seed;
    job_cfg.init_adapter = args.init_adapter;
    job_cfg.checkpoint_dir = args.checkpoint_dir;
    job_cfg.resume = args.resume;
    job_cfg.targets = args.targets;
    job_cfg.neftune_alpha = args.neftune;
    if let Some(ev_steps) = args.eval_every_steps {
        job_cfg.eval_every_steps = ev_steps;
    }
    job_cfg.save_every_steps = args.save_every_steps;
    if eval_examples.is_some() {
        job_cfg.val_ratio = 0.0;
    }
    let cancel = AtomicBool::new(false);

    let report = run_sft_job_dataset(
        model,
        &tok_ds,
        eval_examples.as_deref(),
        &job_cfg,
        &cancel,
        |ev| {
            let mut out = io::stdout().lock();
            match ev {
                TrainJobEvent::Started {
                    model_type,
                    train_examples,
                    val_examples,
                    total_steps,
                    epochs,
                    rank,
                } => {
                    let _ = writeln!(
                        out,
                        "Started SFT ({model_type}, r={rank}): {train_examples} train / \
                         {val_examples} val examples, {epochs} epochs ({total_steps} steps)"
                    );
                }
                TrainJobEvent::Step {
                    epoch,
                    epochs,
                    step,
                    total_steps,
                    lr,
                    train_nll,
                    grad_norm,
                    tok_per_sec,
                    ..
                } => {
                    let _ = writeln!(
                        out,
                        "  [epoch {epoch}/{epochs} step {step}/{total_steps}] lr={lr:.2e} \
                         nll={train_nll:.4} gnorm={grad_norm:.3} {tok_per_sec:.0} tok/s"
                    );
                }
                TrainJobEvent::Eval {
                    epoch,
                    epochs,
                    step,
                    val_nll,
                    best_val_nll,
                    improved,
                    early_stopped,
                } => {
                    let tag = if improved { "best" } else { "plateau" };
                    let _ = writeln!(
                        out,
                        "  [val epoch {epoch}/{epochs} step {step}] val_nll={val_nll:.4} \
                         (best={best_val_nll:.4}, {tag}{})",
                        if early_stopped { ", early stop" } else { "" }
                    );
                }
                TrainJobEvent::Comparison { .. } | TrainJobEvent::Completed { .. } => {}
            }
        },
    )?;

    run_guard.succeed(&serde_json::json!({
        "train_examples": report.train_examples,
        "val_examples": report.val_examples,
        "initial_train_nll": report.initial_train_nll,
        "final_train_nll": report.final_train_nll,
        "best_val_nll": report.best_val_nll,
        "early_stopped": report.early_stopped,
        "elapsed_secs": report.elapsed_secs,
    }));

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "\nDone in {:.1}s | train_nll: {:.4} -> {:.4} | best_val_nll: {} | saved to {}",
        report.elapsed_secs,
        report.initial_train_nll,
        report.final_train_nll,
        report
            .best_val_nll
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.4}")),
        args.out.display(),
    )?;
    if let (Some(init_v), Some(best_v)) = (report.initial_val_nll, report.best_val_nll)
        && init_v > 0.0
    {
        let drop_pct = ((init_v - best_v) / init_v) * 100.0;
        let summary = if drop_pct >= 15.0 {
            if report.early_stopped {
                format!(
                    "Verdict: Held-out error dropped {drop_pct:.0}% ({init_v:.2} -> {best_v:.2}); \
                     stopped early & restored best weights to prevent overfitting."
                )
            } else {
                format!(
                    "Verdict: Held-out error dropped {drop_pct:.0}% ({init_v:.2} -> {best_v:.2}) \
                     with clean generalization — ready to test!"
                )
            }
        } else if drop_pct > 0.0 {
            format!(
                "Verdict: Modest held-out improvement ({drop_pct:.0}%); consider adding 20+ more \
                 examples or increasing --epochs."
            )
        } else {
            "Verdict: Held-out error did not drop — inspect dataset consistency or add more \
             examples."
                .to_owned()
        };
        writeln!(out, "{summary}")?;
    }
    if !report.comparisons.is_empty() {
        writeln!(out, "\nBefore vs After (held-out validation samples):")?;
        for (idx, c) in report.comparisons.iter().enumerate() {
            writeln!(out, "  --- Sample {} ---", idx + 1)?;
            writeln!(out, "  Prompt   : {}", truncate_preview(&c.prompt, 140))?;
            writeln!(out, "  Expected : {}", truncate_preview(&c.expected, 140))?;
            writeln!(
                out,
                "  Base     : {}",
                truncate_preview(&c.base_output, 140)
            )?;
            writeln!(
                out,
                "  Tuned    : {}",
                truncate_preview(&c.tuned_output, 140)
            )?;
        }
    }
    writeln!(
        out,
        "\nTry it immediately:\n  tensa chat --adapter {}\n  tensa serve --lm-model \
         {chosen_model} --lm-adapter tuned={}",
        args.out.display(),
        args.out.display(),
    )?;
    drop(out);

    maybe_push_to_hub(
        push_repo.as_deref(),
        &out_dir_for_push,
        false,
        push_private,
        &format!("Upload tensa SFT PEFT adapter ({chosen_model})"),
    )?;
    Ok(())
}

#[allow(clippy::disallowed_methods)]
fn is_markdown_docs_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let Ok(rd) = std::fs::read_dir(path) else {
        return false;
    };
    let mut has_md_txt = false;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_file()
            && let Some(ext) = p.extension().and_then(|e| e.to_str())
        {
            let lower = ext.to_ascii_lowercase();
            if matches!(lower.as_str(), "parquet" | "jsonl" | "json" | "csv" | "tsv") {
                return false;
            }
            if matches!(lower.as_str(), "md" | "txt") {
                has_md_txt = true;
            }
        }
    }
    has_md_txt
}

fn truncate_preview(s: &str, max_chars: usize) -> String {
    let flat = s.replace(['\n', '\r'], " ");
    let trimmed = flat.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_owned()
    } else {
        let head: String = trimmed.chars().take(max_chars).collect();
        format!("{head}...")
    }
}

/// Entrypoint for `tensa data`.
pub fn run_data(args: DataArgs) -> Result<()> {
    match args.mode {
        DataMode::Inspect(a) => run_data_inspect(a),
        DataMode::Synth(a) => run_data_synth(a),
        DataMode::Pack(a) => run_data_pack(a),
    }
}

fn run_data_inspect(args: DataInspectArgs) -> Result<()> {
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let eval_path = match args.eval_data {
        Some(ref p) => Some(resolve_dataset_input(&p.to_string_lossy())?),
        None => None,
    };
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let report = inspect_sft_dataset_with_eval_from_model_dir(
        &data_path,
        eval_path.as_deref(),
        &model_dir,
        args.max_seq_len,
    )?;
    let mut out = io::stdout().lock();
    if args.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
    } else {
        write!(out, "{}", report.format_report())?;
    }
    if let Some(ref fix_out) = args.fix_out {
        let len_filter = args
            .drop_truncated
            .then_some((args.max_seq_len, model_dir.as_path()));
        let summary = clean_sft_dataset_to_jsonl(&data_path, fix_out, len_filter)?;
        writeln!(
            out,
            "\nCleaned JSONL -> {} (kept {}/{}, removed {} duplicate + {} malformed + {} overlong)",
            fix_out.display(),
            summary.kept_rows,
            summary.input_rows,
            summary.removed_duplicates,
            summary.removed_malformed,
            summary.removed_truncated,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn run_llm_judge_pairwise(
    report: &mut EvalSuiteReport,
    judge_model: &str,
    api_base: &str,
    api_key: &str,
) -> Result<()> {
    let Some(base_samples) = report
        .candidates
        .iter()
        .find(|c| c.name == "base")
        .map(|c| c.samples.clone())
    else {
        return Ok(());
    };
    let adapters: Vec<(String, Vec<_>)> = report
        .candidates
        .iter()
        .filter(|c| c.name != "base")
        .map(|c| (c.name.clone(), c.samples.clone()))
        .collect();
    if adapters.is_empty() {
        return Ok(());
    }

    let url = format!("{}/chat/completions", api_base.trim_end_matches('/'));
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("failed to build HTTP runtime for LLM-as-a-Judge")?;
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(90))
        .build()?;

    let call_judge = |prompt_text: String| -> Result<(tensa_lm_train::JudgeChoice, String)> {
        let mut req = client.post(&url).json(&serde_json::json!({
            "model": judge_model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an impartial, strict pairwise evaluator. Output ONLY valid JSON: {\"winner\":\"A\"|\"B\"|\"TIE\",\"reason\":\"...\"}."
                },
                {"role": "user", "content": prompt_text}
            ]
        }));
        if !api_key.is_empty() {
            req = req.bearer_auth(api_key);
        }
        let body: serde_json::Value = rt.block_on(async {
            let resp = req.send().await?.error_for_status()?;
            resp.json::<serde_json::Value>().await
        })?;
        let text = body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        Ok(parse_judge_response(text))
    };

    for (cand_name, cand_samples) in adapters {
        let mut outcomes = Vec::with_capacity(cand_samples.len());
        for (b, c) in base_samples.iter().zip(&cand_samples) {
            let prompt_forward = build_judge_prompt(&b.prompt, &b.expected, &b.output, &c.output);
            let (forward_choice, rationale) = call_judge(prompt_forward)?;
            let prompt_swapped = build_judge_prompt(&b.prompt, &b.expected, &c.output, &b.output);
            let (swapped_choice, _) = call_judge(prompt_swapped)?;
            let (verdict, position_consistent) =
                aggregate_judge_verdict(forward_choice, swapped_choice);
            outcomes.push(JudgePairOutcome {
                index: b.index,
                prompt: b.prompt.clone(),
                forward_choice,
                swapped_choice,
                verdict,
                position_consistent,
                rationale,
            });
        }
        report.judge_summaries.insert(
            cand_name,
            summarize_judge_outcomes(judge_model.to_owned(), outcomes),
        );
    }
    Ok(())
}

/// Entrypoint for `tensa eval` (quantitative Base vs multi-adapter evaluation).
#[allow(clippy::disallowed_methods)]
pub fn run_eval(args: EvalArgs) -> Result<()> {
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let quant_mode = parse_lm_quant(&args.quant, args.group_size)?;

    let mut candidates = Vec::new();
    for (idx, raw) in args.adapters.iter().enumerate() {
        let (name, path_str) = match raw.split_once('=') {
            Some((n, p)) if !n.trim().is_empty() && !p.trim().is_empty() => {
                (n.trim().to_owned(), p.trim())
            }
            _ => {
                let p = Path::new(raw.trim());
                let fallback = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|n| !n.is_empty())
                    .map_or_else(|| format!("adapter_{}", idx + 1), str::to_owned);
                (fallback, raw.trim())
            }
        };
        let dir = PathBuf::from(path_str);
        if !dir.is_dir() {
            bail!(
                "--adapter `{raw}` directory does not exist: {}",
                dir.display()
            );
        }
        candidates.push(EvalCandidateSpec {
            name,
            adapter_dir: Some(dir),
        });
    }

    let effective_system = args.system.clone().or_else(|| {
        if candidates.len() == 1
            && let Some(ref dir) = candidates[0].adapter_dir
        {
            read_peft_adapter_metadata(dir).1
        } else {
            None
        }
    });
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for eval")?,
    );
    let model = Arc::new(
        CausalLmModel::load_with_quant(backend, &model_dir, quant_mode)?
            .with_system_prompt(effective_system.as_deref()),
    );
    let eos = model.config().eos_token_ids.first().copied();
    let fallback_tpl =
        ChatTemplate::fallback_chatml().with_system_prompt(effective_system.as_deref());
    let eval_tpl = if args.raw_prompt {
        &fallback_tpl
    } else {
        model.chat_template()
    };
    let mut examples = load_sft_jsonl_with_template(
        &data_path,
        model.tokenizer(),
        eval_tpl,
        eos,
        args.max_seq_len,
    )?;
    if let Some(cap) = args.max_examples
        && cap > 0
        && cap < examples.len()
    {
        examples.truncate(cap);
    }

    let reused_base = if let Some(ref base_path) = args.baseline_report {
        let raw = std::fs::read_to_string(base_path).with_context(|| {
            format!("failed reading --baseline-report `{}`", base_path.display())
        })?;
        let prev: EvalSuiteReport = serde_json::from_str(&raw).with_context(|| {
            format!(
                "invalid JSON in --baseline-report `{}`",
                base_path.display()
            )
        })?;
        let base_cand = prev
            .candidates
            .into_iter()
            .find(|c| c.name == "base")
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "--baseline-report `{}` does not contain a `base` candidate",
                    base_path.display()
                )
            })?;
        if base_cand.num_examples != examples.len() {
            bail!(
                "--baseline-report `{}` has {} examples, but current eval dataset has {}",
                base_path.display(),
                base_cand.num_examples,
                examples.len()
            );
        }
        let mut stderr = io::stderr();
        let _ = writeln!(
            stderr,
            "[tensa] reusing cached `base` baseline ({} examples) from {}",
            base_cand.num_examples,
            base_path.display()
        );
        Some(base_cand)
    } else {
        None
    };

    let mut report = run_eval_suite_with_baseline(
        model,
        &examples,
        &candidates,
        args.metric.as_deref(),
        args.generate || args.judge.is_some(),
        args.max_new_tokens,
        args.reward_timeout_ms,
        args.seed,
        reused_base,
    )?;

    if let Some(ref judge_model) = args.judge {
        let api_key = std::env::var(&args.judge_api_key_env).unwrap_or_default();
        let api_base = args.judge_api_base.clone().unwrap_or_else(|| {
            if api_key.is_empty() {
                "http://127.0.0.1:8420/v1".to_owned()
            } else {
                "https://api.openai.com/v1".to_owned()
            }
        });
        run_llm_judge_pairwise(&mut report, judge_model, &api_base, &api_key)?;
    }

    if let Some(ref out_path) = args.out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(out_path, serde_json::to_vec_pretty(&report)?)?;
    }

    let exported_failures = match args.export_failures {
        Some(ref fail_path) => Some((fail_path.clone(), report.export_failures_jsonl(fail_path)?)),
        None => None,
    };

    let mut out = io::stdout().lock();
    if args.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
    } else {
        write!(out, "{}", report.format_table())?;
        for (cand, regs) in &report.regressions {
            if !regs.is_empty() {
                writeln!(out, "\nRegressions in `{cand}` vs base ({}):", regs.len())?;
                for r in regs.iter().take(5) {
                    writeln!(
                        out,
                        "  #{} prompt={} | base={:.2} -> cand={:.2}",
                        r.index,
                        truncate_preview(&r.prompt, 70),
                        r.base_score,
                        r.candidate_score
                    )?;
                }
            }
        }
        if let Some((fail_path, count)) = exported_failures {
            writeln!(
                out,
                "\nExported {count} failure/regression example(s) -> {}",
                fail_path.display()
            )?;
            if count > 0 {
                writeln!(
                    out,
                    "Data flywheel next step:\n  tensa data synth --idea \"Fix failure patterns\" \
                     --seed-examples {} --out harder_cases.jsonl\n  tensa train auto --data {} \
                     --init-adapter <prev_adapter> --out ./peft_v2",
                    fail_path.display(),
                    fail_path.display(),
                )?;
            }
        }
    }

    // Enforce optional CI/CD quality gates (after writing `--out` and `--export-failures`).
    let mut gate_failures = Vec::new();
    for cand in &report.candidates {
        if cand.name == "base" {
            continue;
        }
        if let Some(min_pr) = args.min_pass_rate {
            match cand.pass_rate {
                Some(actual) if actual + 1e-9 < min_pr => {
                    gate_failures.push(format!(
                        "`{}` pass_rate {:.1}% < --min-pass-rate {:.1}%",
                        cand.name,
                        actual * 100.0,
                        min_pr * 100.0
                    ));
                }
                None => {
                    gate_failures.push(format!(
                        "--min-pass-rate requires `--metric` (no pass rate computed for `{}`)",
                        cand.name
                    ));
                }
                _ => {}
            }
        }
        if let Some(max_reg) = args.max_regressions {
            let regs = report.regressions.get(&cand.name).map_or(0, Vec::len);
            if regs > max_reg {
                gate_failures.push(format!(
                    "`{}` regressions {} > --max-regressions {}",
                    cand.name, regs, max_reg
                ));
            }
        }
        if let Some(min_wr) = args.min_win_rate {
            match report.judge_summaries.get(&cand.name) {
                Some(js) if js.win_rate + 1e-9 < min_wr => {
                    gate_failures.push(format!(
                        "`{}` judge win_rate {:.1}% < --min-win-rate {:.1}%",
                        cand.name,
                        js.win_rate * 100.0,
                        min_wr * 100.0
                    ));
                }
                None => {
                    gate_failures.push(format!(
                        "--min-win-rate requires `--judge` (no judge summary computed for `{}`)",
                        cand.name
                    ));
                }
                _ => {}
            }
        }
    }
    if !gate_failures.is_empty() {
        bail!("eval quality gate FAILED: {}", gate_failures.join("; "));
    }
    Ok(())
}

fn run_data_pack(args: DataPackArgs) -> Result<()> {
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let out_path = if args
        .out
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".tok.safetensors"))
    {
        args.out
    } else {
        let mut s = args.out.into_os_string();
        s.push(".tok.safetensors");
        PathBuf::from(s)
    };
    let t0 = Instant::now();
    let meta =
        pack_sft_dataset_from_model_dir(&data_path, &model_dir, &out_path, args.max_seq_len)?;
    {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "Packed {} examples ({} total / {} supervised tokens; p50={} p95={} max={}) -> {} in \
             {:.2}s",
            meta.num_examples,
            meta.total_tokens,
            meta.total_supervised_tokens,
            meta.p50_len,
            meta.p95_len,
            meta.max_len,
            out_path.display(),
            t0.elapsed().as_secs_f64(),
        )?;
        writeln!(
            out,
            "Train directly with zero-copy mmap:\n  tensa train auto --data {} --model {} --out \
             ./my_adapter",
            out_path.display(),
            args.model,
        )?;
    }
    maybe_push_to_hub(
        args.push_to_hub.as_deref(),
        &out_path,
        true,
        args.private,
        &format!("Upload pre-tokenized dataset ({})", args.model),
    )?;
    Ok(())
}

#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
fn run_data_synth(args: DataSynthArgs) -> Result<()> {
    if args.count == 0 || args.count > 10_000 {
        bail!("--count must be in 1..=10000");
    }
    let mut context_block = String::new();
    if let Some(ref seed_path) = args.seed_examples {
        let s = std::fs::read_to_string(seed_path)
            .with_context(|| format!("failed to read --seed-examples `{}`", seed_path.display()))?;
        context_block.push_str("\nSeed examples to match in format and tone:\n");
        context_block.push_str(&s.chars().take(4000).collect::<String>());
        context_block.push('\n');
    }
    if let Some(ref docs_path) = args.docs {
        context_block.push_str("\nReference documentation:\n");
        if docs_path.is_dir() {
            for entry in std::fs::read_dir(docs_path)?.flatten().take(8) {
                let p = entry.path();
                if p.is_file()
                    && let Ok(t) = std::fs::read_to_string(&p)
                {
                    context_block.push_str(&t.chars().take(1500).collect::<String>());
                    context_block.push('\n');
                }
            }
        } else if let Ok(t) = std::fs::read_to_string(docs_path) {
            context_block.push_str(&t.chars().take(6000).collect::<String>());
            context_block.push('\n');
        }
    }

    let mut collected: Vec<(String, String)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let batch_n = 5_usize;
    let max_rounds = (args.count.div_ceil(batch_n) * 3).max(4);

    if let Some(ref api_base) = args.api_base {
        let api_key = std::env::var(&args.api_key_env).unwrap_or_default();
        let url = format!("{}/chat/completions", api_base.trim_end_matches('/'));
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("failed to build HTTP runtime for data synthesis")?;
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()?;

        for round in 0..max_rounds {
            if collected.len() >= args.count {
                break;
            }
            let needed = (args.count - collected.len()).min(batch_n);
            let prompt = build_synth_prompt(&args.idea, &context_block, needed, round);
            let mut req = client.post(&url).json(&serde_json::json!({
                "model": args.api_model,
                "temperature": 0.85,
                "messages": [
                    {"role": "system", "content": "You generate high-quality, diverse supervised fine-tuning pairs as strict JSONL (one JSON object per line with keys `prompt` and `completion`)."},
                    {"role": "user", "content": prompt}
                ]
            }));
            if !api_key.is_empty() {
                req = req.bearer_auth(&api_key);
            }
            let body: serde_json::Value = rt.block_on(async {
                let resp = req.send().await?.error_for_status()?;
                resp.json::<serde_json::Value>().await
            })?;
            let text = body["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("");
            for (p, c) in extract_synth_pairs(text) {
                let key = p.trim().to_ascii_lowercase();
                if !key.is_empty() && !c.trim().is_empty() && seen.insert(key) {
                    collected.push((p, c));
                    if collected.len() >= args.count {
                        break;
                    }
                }
            }
        }
    } else {
        let model_dir = resolve_causal_lm_dir(&args.model)?;
        let quant_mode = parse_lm_quant(&args.quant, 64)?;
        let backend = Arc::new(
            tensa::DefaultBackend::open()
                .context("failed to initialize GPU backend for local data synthesis")?,
        );
        let model = Arc::new(CausalLmModel::load_with_quant(
            backend, &model_dir, quant_mode,
        )?);
        let mut engine = CausalLmInferenceEngine::new(Arc::clone(&model), 2048)?;
        let params = SamplingParams {
            max_new_tokens: 512,
            temperature: 0.85,
            top_k: 40,
            top_p: 0.95,
            stop_token_ids: model.config().eos_token_ids.clone(),
        };

        for round in 0..max_rounds {
            if collected.len() >= args.count {
                break;
            }
            let needed = (args.count - collected.len()).min(batch_n);
            let user_prompt = build_synth_prompt(&args.idea, &context_block, needed, round);
            let msgs = vec![
                ChatMessage {
                    role: "system".to_owned(),
                    content: "Output ONLY JSONL lines of \
                              {\"prompt\":\"...\",\"completion\":\"...\"}."
                        .to_owned(),
                },
                ChatMessage {
                    role: "user".to_owned(),
                    content: user_prompt,
                },
            ];
            let mut prompt_ids = engine.encode_chat_prompt(&msgs)?;
            if prompt_ids.len() > 1536 {
                prompt_ids.truncate(1536);
            }
            let mut raw_text = String::new();
            let _ = engine.generate_stream(
                &prompt_ids,
                &params,
                None,
                None,
                args.seed.wrapping_add(round as u64),
                |_, delta| {
                    raw_text.push_str(delta);
                    true
                },
            )?;
            for (p, c) in extract_synth_pairs(&raw_text) {
                let key = p.trim().to_ascii_lowercase();
                if !key.is_empty() && !c.trim().is_empty() && seen.insert(key) {
                    collected.push((p, c));
                    if collected.len() >= args.count {
                        break;
                    }
                }
            }
        }
    }

    if collected.is_empty() {
        bail!("data synthesis produced 0 valid JSONL examples; try a larger model or --api-base");
    }
    if let Some(parent) = args.out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut lines = String::new();
    for (p, c) in &collected {
        lines.push_str(&serde_json::to_string(&serde_json::json!({
            "prompt": p,
            "completion": c,
        }))?);
        lines.push('\n');
    }
    std::fs::write(&args.out, lines)?;

    {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "Synthesized {} unique examples -> {}\nTrain next with:\n  tensa train auto --data {} \
             --out ./my_adapter",
            collected.len(),
            args.out.display(),
            args.out.display(),
        )?;
    }
    maybe_push_to_hub(
        args.push_to_hub.as_deref(),
        &args.out,
        true,
        args.private,
        "Upload tensa synthesized training dataset",
    )?;
    Ok(())
}

fn build_synth_prompt(idea: &str, context: &str, count: usize, round: usize) -> String {
    format!(
        "Task goal: {idea}\n{context}\nGenerate {count} diverse, realistic training examples \
         (batch #{round}). Output ONLY valid JSONL lines (one JSON object per line with string \
         fields `prompt` and `completion`), with no extra commentary."
    )
}

fn extract_synth_pairs(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    // 1. Try line-by-line JSON objects (most reliable for JSONL)
    for line in raw.lines() {
        let t = line.trim().trim_start_matches('-').trim();
        if t.starts_with('{')
            && t.ends_with('}')
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(t)
            && let (Some(p), Some(c)) = (
                v.get("prompt")
                    .or_else(|| v.get("question"))
                    .and_then(serde_json::Value::as_str),
                v.get("completion")
                    .or_else(|| v.get("answer"))
                    .or_else(|| v.get("output"))
                    .and_then(serde_json::Value::as_str),
            )
        {
            out.push((p.to_owned(), c.to_owned()));
        }
    }
    if !out.is_empty() {
        return out;
    }
    // 2. Fallback: JSON array `[ {"prompt": ..., "completion": ...}, ... ]`
    if let (Some(l), Some(r)) = (raw.find('['), raw.rfind(']'))
        && l < r
        && let Ok(serde_json::Value::Array(arr)) = serde_json::from_str(&raw[l..=r])
    {
        for v in arr {
            if let (Some(p), Some(c)) = (
                v.get("prompt")
                    .or_else(|| v.get("question"))
                    .and_then(serde_json::Value::as_str),
                v.get("completion")
                    .or_else(|| v.get("answer"))
                    .or_else(|| v.get("output"))
                    .and_then(serde_json::Value::as_str),
            ) {
                out.push((p.to_owned(), c.to_owned()));
            }
        }
    }
    out
}

#[allow(clippy::disallowed_methods)]
fn run_train_init(args: TrainInitArgs) -> Result<()> {
    if args.out.exists() && !args.force {
        bail!(
            "`{}` already exists (pass --force to overwrite)",
            args.out.display()
        );
    }
    if let Some(parent) = args.out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.out, TrainRecipeConfig::sample_yaml())?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Wrote starter training recipe -> {}\nEdit as needed and run:\n  tensa train run --config \
         {}",
        args.out.display(),
        args.out.display(),
    )?;
    Ok(())
}

fn run_train_from_config(args: TrainRunConfigArgs) -> Result<()> {
    let cfg = TrainRecipeConfig::from_file(&args.config)?;
    let mode = cfg.mode.trim().to_ascii_lowercase();
    let push_repo = cfg.push_to_hub.clone();
    let push_private = cfg.private;
    let out_dir = cfg.out.clone();
    let chosen_model = cfg.model.clone().unwrap_or_else(|| "qwen3-1.7b".to_owned());

    match mode.as_str() {
        "auto" => run_train_auto(TrainAutoArgs {
            data: PathBuf::from(cfg.data),
            out: cfg.out,
            model: cfg.model,
            eval_data: cfg.eval_data.map(PathBuf::from),
            init_adapter: cfg.init_adapter,
            system: cfg.system,
            checkpoint_dir: cfg.checkpoint_dir,
            resume: cfg.resume,
            reward: cfg.reward,
            epochs: Some(cfg.epochs),
            rank: Some(cfg.rank),
            max_seq_len: Some(cfg.max_seq_len),
            targets: cfg.targets,
            neftune: cfg.neftune_alpha,
            eval_every_steps: (cfg.eval_every_steps > 0).then_some(cfg.eval_every_steps),
            save_every_steps: cfg.save_every_steps,
            push_to_hub: cfg.push_to_hub,
            private: cfg.private,
            dry_run: args.dry_run,
            seed: cfg.seed,
        }),
        "sft" => {
            run_train_sft(TrainSftArgs {
                model: chosen_model.clone(),
                data: PathBuf::from(cfg.data),
                eval_data: cfg.eval_data.map(PathBuf::from),
                out: cfg.out,
                checkpoint_dir: cfg.checkpoint_dir,
                save_every: cfg.save_every_steps as u64,
                resume: cfg.resume,
                init_adapter: cfg.init_adapter,
                quant: cfg.quant,
                group_size: cfg.group_size,
                rank: cfg.rank,
                alpha: cfg.alpha,
                lora_plus: cfg.lora_plus,
                targets: cfg.targets,
                neftune: cfg.neftune_alpha,
                optim_8bit: cfg.optim_8bit,
                epochs: cfg.epochs,
                batch: cfg.batch,
                micro_batch: cfg.micro_batch,
                pack_tokens: cfg.pack_tokens,
                max_seq_len: cfg.max_seq_len,
                raw_prompt: false,
                system: cfg.system,
                lr: cfg.lr,
                weight_decay: cfg.weight_decay,
                max_examples: cfg.max_examples,
                early_stop_patience: cfg.early_stop_patience,
                eval_every_steps: cfg.eval_every_steps,
                reward_cmd: None,
                reward_timeout_ms: 5000,
                seed: cfg.seed,
                plan: args.dry_run,
                plan_json: false,
            })?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa SFT adapter ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        "dpo" => {
            run_train_dpo(TrainDpoArgs {
                model: chosen_model.clone(),
                data: PathBuf::from(cfg.data),
                eval_data: cfg.eval_data.map(PathBuf::from),
                out: cfg.out,
                checkpoint_dir: cfg.checkpoint_dir,
                resume: cfg.resume,
                init_adapter: cfg.init_adapter,
                system: cfg.system,
                beta: cfg.beta,
                quant: cfg.quant,
                group_size: cfg.group_size,
                rank: cfg.rank,
                alpha: cfg.alpha,
                lora_plus: cfg.lora_plus,
                targets: cfg.targets,
                early_stop_patience: cfg.early_stop_patience,
                optim_8bit: cfg.optim_8bit,
                epochs: cfg.epochs,
                batch: cfg.batch,
                max_seq_len: cfg.max_seq_len,
                lr: cfg.lr,
                weight_decay: cfg.weight_decay,
                max_examples: cfg.max_examples,
                seed: cfg.seed,
                plan: args.dry_run,
                plan_json: false,
            })?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa DPO adapter ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        "grpo" => {
            run_train_grpo(TrainGrpoArgs {
                model: chosen_model.clone(),
                data: PathBuf::from(cfg.data),
                eval_data: cfg.eval_data.map(PathBuf::from),
                out: cfg.out,
                checkpoint_dir: cfg.checkpoint_dir,
                resume: cfg.resume,
                init_adapter: cfg.init_adapter,
                system: cfg.system,
                algo: cfg.algo,
                group_size: cfg.group_size_rl,
                max_new_tokens: cfg.max_new_tokens,
                temperature: 0.9,
                top_k: 0,
                top_p: 0.95,
                kl_coef: cfg.kl_coef,
                ppo_epochs: 1,
                quant: cfg.quant,
                group_size_quant: cfg.group_size,
                rank: cfg.rank,
                alpha: cfg.alpha,
                lora_plus: cfg.lora_plus,
                targets: cfg.targets,
                early_stop_patience: cfg.early_stop_patience,
                optim_8bit: cfg.optim_8bit,
                epochs: cfg.epochs,
                batch: cfg.batch,
                max_prompt_len: cfg.max_seq_len,
                lr: cfg.lr,
                weight_decay: cfg.weight_decay,
                max_examples: cfg.max_examples,
                reward: cfg.reward,
                reward_cmd: None,
                reward_timeout_ms: 5000,
                seed: cfg.seed,
                plan: args.dry_run,
                plan_json: false,
            })?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa GRPO adapter ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        "cartridge" => {
            run_train_cartridge(TrainCartridgeArgs {
                model: chosen_model.clone(),
                data: PathBuf::from(cfg.data),
                out: cfg.out,
                slots: cfg.slots,
                quant: cfg.quant,
                group_size: cfg.group_size,
                epochs: cfg.epochs,
                batch: cfg.batch,
                max_seq_len: cfg.max_seq_len,
                lr: cfg.lr,
                seed: cfg.seed,
                plan: args.dry_run,
                plan_json: false,
            })?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa Context Cartridge ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        other => bail!("unsupported mode `{other}` in `{}`", args.config.display()),
    }
}

#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
fn run_train_sweep(args: TrainSweepArgs) -> Result<()> {
    let cfg = TrainRecipeConfig::from_file(&args.config)?;
    let mode = cfg.mode.trim().to_ascii_lowercase();
    if !matches!(mode.as_str(), "auto" | "sft") {
        bail!(
            "tensa train sweep currently supports SFT recipes (`mode: auto` or `mode: sft`), got \
             `mode: {mode}`"
        );
    }
    let trials = cfg.expand_sweep_trials(args.max_trials)?;
    let chosen_model = cfg.model.clone().unwrap_or_else(|| "qwen3-1.7b".to_owned());

    if args.dry_run {
        let mut out = io::stdout().lock();
        if args.json {
            writeln!(out, "{}", serde_json::to_string_pretty(&trials)?)?;
        } else {
            writeln!(
                out,
                "tensa train sweep (dry-run) | model={chosen_model} | data={} | trials={}",
                cfg.data,
                trials.len()
            )?;
            writeln!(
                out,
                "  {:<28} {:>4} {:>9} {:>3} {:>5}  OUT_DIR",
                "TRIAL", "r", "LR", "EP", "L+"
            )?;
            for t in &trials {
                writeln!(
                    out,
                    "  {:<28} {:>4} {:>9.2e} {:>3} {:>5.1}  {}",
                    t.name,
                    t.rank,
                    t.lr,
                    t.epochs,
                    t.lora_plus,
                    t.out_dir.display()
                )?;
            }
        }
        return Ok(());
    }

    let data_path = resolve_dataset_input(&cfg.data)?;
    let eval_path = match cfg.eval_data {
        Some(ref ev) => Some(resolve_dataset_input(ev)?),
        None => None,
    };
    let model_dir = resolve_causal_lm_dir(&chosen_model)?;
    let quant_mode = parse_lm_quant(&cfg.quant, cfg.group_size)?;

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "sweep",
                "local",
                &chosen_model,
                &cfg.quant,
                cfg.rank,
                &cfg.out,
                &serde_json::json!({ "trials": trials.len(), "data": cfg.data }),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for sweep")?,
    );
    {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "tensa train sweep | device={} | model={chosen_model} | quant={quant_mode:?} | \
             trials={} (shared frozen base model + mmap cache)",
            backend.device_name(),
            trials.len(),
        )?;
    }
    let model = Arc::new(
        CausalLmModel::load_with_quant(backend, &model_dir, quant_mode)?
            .with_system_prompt(cfg.system.as_deref()),
    );
    let eos = model.config().eos_token_ids.first().copied();
    let tok_hash = compute_tokenizer_fingerprint(&model_dir);
    let (tok_ds, cache_path, cache_hit) = load_or_build_tokenized_dataset(
        &data_path,
        &default_tok_cache_dir(),
        model.tokenizer(),
        &tok_hash,
        model.chat_template(),
        &tok_hash,
        eos,
        cfg.max_seq_len,
    )?;
    let eval_examples = match eval_path {
        Some(ref ep) => Some(load_sft_jsonl_with_template(
            ep,
            model.tokenizer(),
            model.chat_template(),
            eos,
            cfg.max_seq_len,
        )?),
        None => None,
    };
    {
        let meta = tok_ds.meta();
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "  tok_cache ({}) : {} examples | {} tok | {}",
            if cache_hit { "mmap hit" } else { "built+mmap" },
            meta.num_examples,
            meta.total_tokens,
            cache_path.display(),
        )?;
    }

    let capped_slice: Option<Vec<CausalExample>> = cfg.max_examples.and_then(|cap| {
        if cap > 0 && cap < tok_ds.len() {
            Some((0..cap).filter_map(|i| tok_ds.get(i)).collect())
        } else {
            None
        }
    });

    let cancel = AtomicBool::new(false);
    let mut outcomes = Vec::with_capacity(trials.len());

    for trial in &trials {
        {
            let mut out = io::stdout().lock();
            writeln!(
                out,
                "\n==> [{}/{}] {} (r={}, lr={:.2e}, epochs={}, lora_plus={:.1})",
                trial.index,
                trials.len(),
                trial.name,
                trial.rank,
                trial.lr,
                trial.epochs,
                trial.lora_plus,
            )?;
        }
        let job_cfg = SftJobConfig {
            out_dir: trial.out_dir.clone(),
            rank: trial.rank,
            alpha: trial.alpha,
            lora_plus: trial.lora_plus,
            optim_8bit: cfg.optim_8bit,
            lr: trial.lr,
            weight_decay: cfg.weight_decay,
            epochs: trial.epochs,
            batch_size: cfg.batch,
            micro_batch: cfg.micro_batch,
            pack_tokens: cfg.pack_tokens,
            val_ratio: if eval_examples.is_some() { 0.0 } else { 0.1 },
            early_stop_patience: cfg.early_stop_patience,
            compare_samples: 0,
            compare_max_new_tokens: 0,
            seed: cfg.seed,
            init_adapter: cfg.init_adapter.clone(),
            checkpoint_dir: None,
            resume: None,
            targets: cfg.targets.clone(),
            neftune_alpha: cfg.neftune_alpha,
            eval_every_steps: cfg.eval_every_steps,
            save_every_steps: 0,
        };
        let on_event = |ev: TrainJobEvent| {
            if let TrainJobEvent::Eval {
                epoch,
                epochs,
                step,
                val_nll,
                best_val_nll,
                early_stopped,
                ..
            } = ev
            {
                let mut out = io::stdout().lock();
                let _ = writeln!(
                    out,
                    "    [val {epoch}/{epochs} step {step}] val_nll={val_nll:.4} \
                     (best={best_val_nll:.4}{})",
                    if early_stopped { ", early stop" } else { "" }
                );
            }
        };
        let rep = if let Some(ref slice) = capped_slice {
            run_sft_job_dataset(
                Arc::clone(&model),
                slice.as_slice(),
                eval_examples.as_deref(),
                &job_cfg,
                &cancel,
                on_event,
            )?
        } else {
            run_sft_job_dataset(
                Arc::clone(&model),
                &tok_ds,
                eval_examples.as_deref(),
                &job_cfg,
                &cancel,
                on_event,
            )?
        };
        outcomes.push(SweepTrialOutcome {
            index: trial.index,
            name: trial.name.clone(),
            lr: trial.lr,
            rank: trial.rank,
            epochs: trial.epochs,
            lora_plus: trial.lora_plus,
            out_dir: trial.out_dir.clone(),
            initial_train_nll: rep.initial_train_nll,
            final_train_nll: rep.final_train_nll,
            best_val_nll: rep.best_val_nll,
            early_stopped: rep.early_stopped,
            elapsed_secs: rep.elapsed_secs,
        });
    }

    let sweep_report = SweepReport::from_outcomes(chosen_model.clone(), cfg.data.clone(), outcomes);
    std::fs::create_dir_all(&cfg.out)?;
    let report_path = cfg.out.join("sweep_report.json");
    std::fs::write(&report_path, serde_json::to_vec_pretty(&sweep_report)?)?;

    let total_sweep_secs: f64 = sweep_report.trials.iter().map(|t| t.elapsed_secs).sum();
    let best_trial = sweep_report.trials.first();
    run_guard.succeed(&serde_json::json!({
        "trials": sweep_report.trials.len(),
        "winner": sweep_report.winner,
        "best_val_nll": best_trial.and_then(|t| t.best_val_nll),
        "final_train_nll": best_trial.map(|t| t.final_train_nll),
        "elapsed_secs": total_sweep_secs,
        "report_path": report_path,
    }));

    let mut out = io::stdout().lock();
    if args.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&sweep_report)?)?;
    } else {
        writeln!(out)?;
        write!(out, "{}", sweep_report.format_leaderboard())?;
        writeln!(out, "\nSaved sweep report -> {}", report_path.display())?;
        if let Some(ref win_dir) = sweep_report.winner_out_dir {
            let eval_target = cfg.eval_data.as_deref().unwrap_or(&cfg.data);
            writeln!(
                out,
                "Evaluate winner:\n  tensa eval --model {chosen_model} --data {eval_target} \
                 --adapter winner={}",
                win_dir.display(),
            )?;
        }
    }
    Ok(())
}

fn run_train_runs(args: TrainRunsArgs) -> Result<()> {
    let store = TrainRunStore::open_default()?;
    let runs = store.list_recent(args.limit)?;
    let mut out = io::stdout().lock();
    if args.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&runs)?)?;
        return Ok(());
    }
    if runs.is_empty() {
        writeln!(out, "No training runs recorded yet.")?;
        return Ok(());
    }
    writeln!(
        out,
        "{:<16} {:<10} {:<10} {:<6} {:<18} {:>9} {:>9} {:>7}  OUT_DIR",
        "RUN_ID", "MODE", "STATUS", "QUANT", "MODEL", "VAL_NLL", "TRAIN_NLL", "TIME"
    )?;
    for r in runs {
        let m: serde_json::Value =
            serde_json::from_str(&r.metrics_json).unwrap_or(serde_json::Value::Null);
        let val_s = m
            .get("best_val_nll")
            .or_else(|| m.get("bestValNll"))
            .and_then(serde_json::Value::as_f64)
            .map_or_else(|| "—".to_owned(), |v| format!("{v:.4}"));
        let train_s = m
            .get("final_train_nll")
            .or_else(|| m.get("finalTrainNll"))
            .or_else(|| m.get("final_loss"))
            .and_then(serde_json::Value::as_f64)
            .map_or_else(|| "—".to_owned(), |v| format!("{v:.4}"));
        let time_s = m
            .get("elapsed_secs")
            .or_else(|| m.get("elapsedSecs"))
            .and_then(serde_json::Value::as_f64)
            .map_or_else(|| "—".to_owned(), |v| format!("{v:.1}s"));
        writeln!(
            out,
            "{:<16} {:<10} {:<10} {:<6} {:<18} {:>9} {:>9} {:>7}  {}",
            r.run_id, r.mode, r.status, r.quant, r.model, val_s, train_s, time_s, r.out_dir,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod stage_b_tests {
    use std::collections::BTreeMap;

    use tensa_lm_train::{EvalCandidateSummary, EvalSampleOutcome, JudgeVerdict};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    #[test]
    fn test_should_run_position_swapped_llm_judge_over_http() {
        // Spin up a local mock OpenAI /v1/chat/completions server that prefers whichever response
        // contains "GOOD_ANSWER" (consistent win) and always picks Response A for "BIAS_CASE"
        // (pure position bias -> must cancel to Tie!).
        let std_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = std_listener.local_addr().expect("local_addr");
        std_listener.set_nonblocking(true).expect("nonblocking");

        let server_thread = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("rt");
            rt.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(std_listener).expect("tokio bind");
                // 2 examples * 2 passes (forward + swapped) = 4 requests
                for _ in 0..4 {
                    let (mut sock, _) = listener.accept().await.expect("accept");
                    let mut buf = vec![0_u8; 16_384];
                    let n = sock.read(&mut buf).await.expect("read");
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let winner = if req.contains("BIAS_CASE") {
                        "A"
                    } else if let (Some(pos_a), Some(pos_b)) =
                        (req.find("[Response A]"), req.find("[Response B]"))
                    {
                        let part_a = &req[pos_a..pos_b];
                        if part_a.contains("GOOD_ANSWER") {
                            "A"
                        } else {
                            "B"
                        }
                    } else {
                        "TIE"
                    };
                    let body = serde_json::json!({
                        "choices": [{
                            "message": {
                                "content": format!("{{\"winner\":\"{winner}\",\"reason\":\"mock\"}}")
                            }
                        }]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \
                         {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write");
                }
            });
        });

        let mut report = EvalSuiteReport {
            model_type: "qwen3".to_owned(),
            metric: None,
            num_examples: 2,
            candidates: vec![
                EvalCandidateSummary {
                    name: "base".to_owned(),
                    num_examples: 2,
                    mean_nll: 2.0,
                    perplexity: 2.0_f64.exp(),
                    mean_score: None,
                    pass_rate: None,
                    avg_output_chars: 10.0,
                    avg_latency_ms: 5.0,
                    samples: vec![
                        EvalSampleOutcome {
                            index: 0,
                            prompt: "Q1".to_owned(),
                            expected: "GOOD_ANSWER".to_owned(),
                            output: "WEAK_ANSWER".to_owned(),
                            nll: 2.0,
                            score: None,
                            passed: None,
                            latency_ms: 5,
                        },
                        EvalSampleOutcome {
                            index: 1,
                            prompt: "BIAS_CASE".to_owned(),
                            expected: "ref".to_owned(),
                            output: "ans1".to_owned(),
                            nll: 2.0,
                            score: None,
                            passed: None,
                            latency_ms: 5,
                        },
                    ],
                },
                EvalCandidateSummary {
                    name: "v1".to_owned(),
                    num_examples: 2,
                    mean_nll: 1.0,
                    perplexity: 1.0_f64.exp(),
                    mean_score: None,
                    pass_rate: None,
                    avg_output_chars: 10.0,
                    avg_latency_ms: 5.0,
                    samples: vec![
                        EvalSampleOutcome {
                            index: 0,
                            prompt: "Q1".to_owned(),
                            expected: "GOOD_ANSWER".to_owned(),
                            output: "GOOD_ANSWER".to_owned(),
                            nll: 1.0,
                            score: None,
                            passed: None,
                            latency_ms: 5,
                        },
                        EvalSampleOutcome {
                            index: 1,
                            prompt: "BIAS_CASE".to_owned(),
                            expected: "ref".to_owned(),
                            output: "ans2".to_owned(),
                            nll: 1.0,
                            score: None,
                            passed: None,
                            latency_ms: 5,
                        },
                    ],
                },
            ],
            regressions: BTreeMap::new(),
            judge_summaries: BTreeMap::new(),
        };

        let api_base = format!("http://{addr}/v1");
        run_llm_judge_pairwise(&mut report, "mock-judge", &api_base, "").expect("judge run");
        server_thread.join().expect("server thread");

        let summary = report.judge_summaries.get("v1").expect("v1 judge summary");
        assert_eq!(summary.total, 2);
        assert_eq!(summary.wins, 1);
        assert_eq!(summary.ties, 1);
        assert_eq!(summary.losses, 0);
        assert_eq!(summary.outcomes[0].verdict, JudgeVerdict::Win);
        assert!(summary.outcomes[0].position_consistent);
        assert_eq!(summary.outcomes[1].verdict, JudgeVerdict::Tie);
        assert!(!summary.outcomes[1].position_consistent);
    }
}
