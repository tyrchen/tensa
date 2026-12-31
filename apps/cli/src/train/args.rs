//! CLI argument definitions for `tensa train` subcommands.
#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::{Args, Subcommand};

/// Top-level `tensa train` subcommand arguments.
#[derive(Debug, Args)]
pub struct TrainArgs {
    /// Export a Perfetto / Chrome Trace JSON timeline (`ui.perfetto.dev`) to this path on exit.
    #[arg(long, global = true)]
    pub profile: Option<PathBuf>,
    /// Enable autograd `--detect-anomaly` to pinpoint the first `NaN`/`Inf` op and source line.
    #[arg(long, global = true, default_value_t = false)]
    pub detect_anomaly: bool,
    /// Training mode (`sft`, `full`, `dus`, `dpo`, `grpo`, `asr`, `router`, `cartridge`, `merge`,
    /// `runs`, `decider`).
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
    /// [Full-FT / QAT] Full-parameter BF16 fine-tuning & Group-STE QAT with zero-sync GPU
    /// optimizer, atomic resume, sharded Safetensors export, and bit-exact Q4/Q8 export.
    Full(TrainFullArgs),
    /// [Distillation] 1 MiB chunked online/offline Top-K KL distillation (117x lower logits VRAM).
    Distill(super::dispatch::TrainDistillArgs),
    /// [Teacher Cache] Extract offline sparse Top-K teacher logprobs JSONL from any supported
    /// model (`CausalLmModel`, `Qwen4`, `Gemma4`) for zero-VRAM-overhead offline distillation.
    CacheTopk(super::cache_topk::TrainCacheTopkArgs),
    /// [Depth Up-Scaling] Zero-Init DUS layer interpolation with Step-0 identity verification.
    Dus(TrainDusArgs),
    /// [Preference / DPO] Align the model using `(prompt, chosen, rejected)` preference pairs with
    /// zero extra reference-model VRAM.
    Dpo(TrainDpoArgs),
    /// [Rule-Verified RL] Optimize reasoning/format via GRPO/RLOO whenever an automatic rule
    /// (`exact`, `json`, `regex`, `exit-code`, `cmd`) can score completions.
    Grpo(TrainGrpoArgs),
    /// [Speech ASR] Fine-tune multimodal `AuT` (`Qwen3-ASR` style) or Cohere Transcribe 2.0 ASR
    /// models with per-submodule policies (`encoder`, `projector`, `llm`) and KL regularization.
    Asr(TrainAsrArgs),
    /// [Reranker] Train a bidirectional cross-encoder listwise candidate reranker with optional
    /// teacher KL distillation and Group-STE QAT.
    Reranker(TrainRerankerArgs),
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
    /// [Traces] Import OpenAI / `tensa serve` production logs into clean zero-leakage train/eval
    /// JSONL datasets.
    TraceImport(super::dispatch::TrainTraceImportArgs),
    /// [Security] Verify a sealed `tensa.artifact/1` bundle (SHA-256, safety, template probe).
    VerifyArtifact(super::dispatch::TrainVerifyArtifactArgs),
    /// [Worker] Run a pull-based single-GPU training worker polling a `tensa-server` queue.
    Worker(super::dispatch::TrainWorkerArgs),
    /// [Data Factory] Verify Best-of-N candidates with semantic dedup and 4-way SFT/DPO/GRPO/Eval
    /// split.
    SynthFactory(super::flywheel_cli::TrainSynthFactoryArgs),
    /// [Eval Gate] Run deterministic task-level evaluation & regression promotion gate.
    EvalGate(super::flywheel_cli::TrainEvalGateArgs),
    /// [Audio Flywheel] Run cross-modal TTS->ASR filtering or ASR+UTMOS+WeSpeaker->TTS DPO mining.
    AudioFlywheel(super::flywheel_cli::TrainAudioFlywheelArgs),
    /// [Pre-Flight Probe] Run a real 2-step single-GPU throughput/VRAM micro-probe & optional LR
    /// finder before launching long training.
    Probe(super::dx_cli::TrainProbeArgs),
    /// [GGUF Export] Pure-Rust zero-Python export from Safetensors to GGUF v3 (`f16`, `q8_0`,
    /// `q4_0`) for llama.cpp / Ollama.
    ExportGguf(super::dx_cli::TrainExportGgufArgs),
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
    /// Frozen base quantization (`bf16`, `q8`, `q4`, or `dynamic_q4`).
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
    /// Activation checkpointing mode (`auto`, `off`, `selective`, `full`, or `every:<K>`).
    #[arg(long, default_value = "auto")]
    pub checkpointing: String,
    /// Disable whole-step CUDA Graph capture/replay (forces eager kernel submission for
    /// debugging).
    #[arg(long)]
    pub no_cuda_graph: bool,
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
    /// Frozen base quantization (`bf16`, `q8`, `q4`, or `dynamic_q4`).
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
    /// Policy loss estimator (`grpo`, `gspo`, or `cispo`).
    #[arg(long, default_value = "grpo")]
    pub policy_loss: String,
    /// Enable DAPO stability preset (Clip-Higher 0.20/0.28, dynamic zero-variance group skipping,
    /// `kl_coef = 0.0` unless explicitly overridden).
    #[arg(long)]
    pub dapo: bool,
    /// Lower PPO/DAPO importance-ratio clip bound (`epsilon_low`, default 0.20).
    #[arg(long)]
    pub clip_eps_low: Option<f32>,
    /// Upper PPO/DAPO importance-ratio clip bound (`epsilon_high`; 0.28 in DAPO Clip-Higher).
    #[arg(long)]
    pub clip_eps_high: Option<f32>,
    /// Skip rollout groups whose rewards all tie (zero advantage variance).
    #[arg(long)]
    pub dynamic_sampling: bool,
    /// Optional DAPO overlong soft reward penalty buffer in tokens (`0` disables).
    #[arg(long, default_value_t = 0)]
    pub overlong_buffer: usize,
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
    /// Frozen base quantization (`bf16`, `q8`, `q4`, or `dynamic_q4`).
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
    /// Use single-process `SharedBaseModelBridge` (`ContinuousBatchEngine` Paged KV + Radix Prefix
    /// Cache + zero-copy `SharedLoraOverlay` + automatic KV revision invalidation) for rollouts.
    #[arg(long)]
    pub shared_bridge: bool,
    /// Optional explicit physical KV-cache block count when `--shared-bridge` is enabled.
    #[arg(long)]
    pub kv_blocks: Option<usize>,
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
    /// Frozen base quantization (`bf16`, `q8`, `q4`, or `dynamic_q4`).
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
    /// Frozen base quantization (`bf16`, `q8`, `q4`, or `dynamic_q4`).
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

/// Arguments for `tensa train full` (full-parameter BF16 fine-tuning & Group-STE QAT).
#[derive(Debug, Args)]
pub struct TrainFullArgs {
    /// Local HF base model directory or cached preset (`qwen3-0.6b`, `qwen3-1.7b`, etc.).
    #[arg(long)]
    pub model: String,
    /// Supervised training dataset (`.jsonl`, `.parquet`, `.tok.safetensors`, or `hf:...`).
    #[arg(long)]
    pub data: PathBuf,
    /// Optional held-out evaluation dataset (`.jsonl`, `.parquet`, or `hf:...`).
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Output directory for exported sharded Safetensors (or quantized MLX Safetensors).
    #[arg(long, short)]
    pub out: PathBuf,
    /// Optional atomic checkpoint directory for resumable training state.
    #[arg(long)]
    pub checkpoint_dir: Option<PathBuf>,
    /// Optional existing atomic checkpoint directory to resume from.
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// Optional intra-epoch checkpoint interval in optimizer steps (`0` = end-of-epoch).
    #[arg(long, default_value_t = 0)]
    pub save_every: u64,
    /// Enable 8-bit block-quantized AdamW (`3.94x` smaller optimizer memory).
    #[arg(long)]
    pub optim_8bit: bool,
    /// Freeze token embeddings (and tied `lm_head` when tied).
    #[arg(long)]
    pub freeze_embeddings: bool,
    /// Training epochs.
    #[arg(long, default_value_t = 1)]
    pub epochs: usize,
    /// Effective optimizer batch size (examples per optimizer step).
    #[arg(long, default_value_t = 4)]
    pub batch: usize,
    /// Packed varlen GPU micro-batch size per forward/backward command batch (`0` = same as
    /// `--batch`; automatically backs off on GPU OOM).
    #[arg(long, default_value_t = 0)]
    pub micro_batch: usize,
    /// Optional token budget per packed varlen micro-batch (`0` disables dynamic token packing).
    #[arg(long, default_value_t = 0)]
    pub pack_tokens: usize,
    /// Activation checkpointing mode (`auto`, `off`, `selective`, `full`, or `every:<K>`).
    #[arg(long, default_value = "auto")]
    pub checkpointing: String,
    /// Disable whole-step CUDA Graph capture/replay (forces eager kernel submission for
    /// debugging).
    #[arg(long)]
    pub no_cuda_graph: bool,
    /// Stop early and restore the best validation snapshot after this many non-improving eval
    /// checkpoints when `--eval-data` is provided (`0` disables early stopping).
    #[arg(long, default_value_t = 0)]
    pub early_stop_patience: usize,
    /// Run held-out validation every `N` optimizer steps (`0` = end-of-epoch only).
    #[arg(long, default_value_t = 0)]
    pub eval_every_steps: usize,
    /// Maximum sequence length in tokens.
    #[arg(long, default_value_t = 1024)]
    pub max_seq_len: usize,
    /// Optional system prompt prepended to examples.
    #[arg(long)]
    pub system: Option<String>,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 2e-5)]
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f32,
    /// Global L2 gradient clipping threshold (`<= 0` disables).
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f32,
    /// Blackwell microscaling precision mode (`bf16`, `mxfp8`, or `nvfp4`).
    #[arg(long, default_value = "bf16")]
    pub precision: String,
    /// Enable deterministic stochastic rounding for `nvfp4` block-16 STE projections.
    #[arg(long)]
    pub stochastic_rounding: bool,
    /// Optional cap on loaded training examples (`0` = all).
    #[arg(long, default_value_t = 0)]
    pub max_examples: usize,
    /// Enable Group-STE QAT with bit width (`2`, `3`, `4`, `6`, `8`; omit to disable QAT).
    #[arg(long)]
    pub qat_bits: Option<u8>,
    /// Group-STE QAT quantization group size (`32`, `64`, `128`).
    #[arg(long, default_value_t = 64)]
    pub qat_group_size: usize,
    /// Group-STE QAT scheme (`mlx_affine` or `symmetric`).
    #[arg(long, default_value = "mlx_affine")]
    pub qat_scheme: String,
    /// Comma-separated glob patterns excluded from QAT (e.g. `embed_tokens,lm_head`).
    #[arg(long, default_value = "embed_tokens,lm_head")]
    pub qat_exclude: String,
    /// Export bit-exact quantized MLX-affine Safetensors (`--qat-bits` required).
    #[arg(long)]
    pub export_quantized: bool,
    /// Assert zero D2H host syncs during GPU optimizer steps via `SyncAuditGuard`.
    #[arg(long)]
    pub sync_audit: bool,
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

/// Arguments for `tensa train dus` (Zero-Init Depth Up-Scaling layer interpolation).
#[derive(Debug, Args)]
pub struct TrainDusArgs {
    /// Source HuggingFace Safetensors checkpoint directory or preset.
    #[arg(long)]
    pub model: String,
    /// Expanded target `num_hidden_layers` (`>= source num_hidden_layers`).
    #[arg(long)]
    pub target_layers: usize,
    /// Layer key prefix inside Safetensors (`model.layers.`).
    #[arg(long, default_value = "model.layers.")]
    pub layer_prefix: String,
    /// Output directory for the expanded Safetensors checkpoint.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Run Step-0 forward logit identity check against the base checkpoint.
    #[arg(long)]
    pub verify_step0_identity: bool,
    /// Maximum allowed Step-0 log-prob difference when `--verify-step0-identity` is set.
    #[arg(long, default_value_t = 1e-3)]
    pub max_identity_diff: f32,
}

/// Arguments for `tensa train merge` (offline zero-VRAM PEFT LoRA/DoRA or Model
/// Soup/TIES/DARE/Nullspace-Graft).
#[derive(Debug, Args)]
pub struct TrainMergeArgs {
    /// Merge strategy (`peft`, `soup`, `ties`, `dare`, `nullspace-graft`).
    #[arg(long, default_value = "peft")]
    pub method: String,
    /// Local HF base model directory or preset (required for `peft`, `ties`, `dare`,
    /// `nullspace-graft`).
    #[arg(long)]
    pub model: Option<String>,
    /// Trained PEFT LoRA/DoRA adapter directory (required for `peft`).
    #[arg(long)]
    pub adapter: Option<PathBuf>,
    /// Input checkpoint directories to merge (for `soup`, `ties`, `dare`, `nullspace-graft`;
    /// repeat or comma-separate). `nullspace-graft` expects `[primary, secondary]`.
    #[arg(long, value_delimiter = ',')]
    pub inputs: Vec<PathBuf>,
    /// Optional per-input merge weights (defaults to equal weights; for `nullspace-graft`,
    /// defaults to `[1.0, 1.0]` as `[primary_scale, secondary_scale]`).
    #[arg(long, value_delimiter = ',')]
    pub weights: Vec<f32>,
    /// Fraction of largest-magnitude task-vector entries kept for `ties` (`0 < density <= 1`).
    #[arg(long, default_value_t = 0.2)]
    pub density: f32,
    /// Bernoulli drop probability for `dare` (`0 <= drop_rate < 1`).
    #[arg(long, default_value_t = 0.5)]
    pub drop_rate: f32,
    /// Global task-vector scale `lambda` for `ties`.
    #[arg(long, default_value_t = 1.0)]
    pub lambda: f32,
    /// Top-k right singular subspace rank protected on the primary specialist for
    /// `nullspace-graft` (`>= 1`).
    #[arg(long, default_value_t = 16)]
    pub rank_k: usize,
    /// Polyak EMA primary weight for 1D/norm/router/bus tensors in `nullspace-graft` (`[0, 1]`).
    #[arg(long, default_value_t = 0.75)]
    pub bus_ema_weight: f32,
    /// Deterministic PRNG seed for `dare` and `nullspace-graft`.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Output directory for the merged standalone HuggingFace model.
    #[arg(long, short)]
    pub out: PathBuf,
}

/// Arguments for `tensa train asr` (multimodal `AuT`/`Qwen3-ASR` or Cohere Transcribe 2.0 ASR).
#[derive(Debug, Args)]
pub struct TrainAsrArgs {
    /// ASR model preset (`nano`, `full`), HF repo ID (`Qwen/Qwen3-ASR-0.6B`), or local directory.
    #[arg(long, default_value = "nano")]
    pub model: String,
    /// ASR architecture selector (`auto`, `cohere`, or `aut-asr`). `auto` inspects `config.json`.
    #[arg(long, default_value = "auto")]
    pub arch: String,
    /// Audio-transcript dataset JSONL (`{"audio": "clip.wav", "text": "target transcript"}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Output directory for exported Safetensors adapter/checkpoint bundle.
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
    /// Audio encoder submodule policy for `aut-asr` (`freeze`, `lora`, `dora`, `qat`, `full`).
    #[arg(long, default_value = "lora")]
    pub encoder_policy: String,
    /// Cross-modal projector submodule policy for `aut-asr` (`freeze`, `lora`, `dora`, `qat`,
    /// `full`).
    #[arg(long, default_value = "full")]
    pub projector_policy: String,
    /// LLM backbone/head submodule policy for `aut-asr` (`freeze`, `lora`, `dora`, `qat`, `full`).
    #[arg(long, default_value = "lora")]
    pub llm_policy: String,
    /// Optional existing adapter directory to warm-start from.
    #[arg(long)]
    pub init_adapter: Option<PathBuf>,
    /// LoRA / DoRA rank `r` (`1..=512`).
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// LoRA / DoRA alpha scaling (defaults to `2 * rank`).
    #[arg(long)]
    pub alpha: Option<f32>,
    /// KL-to-base regularization weight (`0.1` prevents catastrophic forgetting on general
    /// speech).
    #[arg(long, default_value_t = 0.1)]
    pub kl_coef: f32,
    /// Training epochs.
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
    /// Print static parameter and memory plan without allocating GPU memory and exit.
    #[arg(long)]
    pub plan: bool,
    /// Print static plan as JSON without allocating GPU memory and exit.
    #[arg(long)]
    pub plan_json: bool,
    /// Validate config and print plan without running training.
    #[arg(long)]
    pub dry_run: bool,
}

/// Arguments for `tensa train reranker` (bidirectional cross-encoder listwise reranker).
#[derive(Debug, Args)]
pub struct TrainRerankerArgs {
    /// Local HF checkpoint directory, preset (`qwen3-0.6b`, `qwen3-1.7b`), or HF `owner/repo`.
    #[arg(long, default_value = "qwen3-0.6b")]
    pub model: String,
    /// Candidate-group JSONL (`{"context": "...", "query": "...", "candidates": [...], "gold_idx":
    /// 0, "base_scores": [...], "teacher_scores": [...]}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Optional held-out evaluation candidate-group JSONL.
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    /// Output directory for exported `model.safetensors` + `reranker_config.json`.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Optional truncated bidirectional encoder depth (`1..=num_hidden_layers`; omit for full
    /// depth).
    #[arg(long)]
    pub num_layers: Option<usize>,
    /// Maximum packed sequence length in tokens.
    #[arg(long, default_value_t = 256)]
    pub max_seq_len: usize,
    /// Training epochs.
    #[arg(long, default_value_t = 3)]
    pub epochs: usize,
    /// Candidate groups per optimizer step.
    #[arg(long, default_value_t = 4)]
    pub batch: usize,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 1e-4)]
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 1e-2)]
    pub weight_decay: f32,
    /// Global L2 gradient clip norm (`<= 0` disables).
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f32,
    /// Listwise hard-label cross-entropy loss weight.
    #[arg(long, default_value_t = 1.0)]
    pub ce_weight: f32,
    /// Teacher-score KL divergence weight (`0.0` disables).
    #[arg(long, default_value_t = 0.0)]
    pub teacher_kl_coef: f32,
    /// Softmax temperature `T > 0` for teacher KL divergence.
    #[arg(long, default_value_t = 1.0)]
    pub teacher_temperature: f32,
    /// Optional Causal LM teacher checkpoint or HF `owner/repo` used to score candidate groups
    /// missing `teacher_scores` before training.
    #[arg(long)]
    pub teacher: Option<String>,
    /// Teacher quantization mode when `--teacher` is set (`bf16`, `q8`, or `q4`).
    #[arg(long, default_value = "q4")]
    pub teacher_quant: String,
    /// Optional JSONL path to read/write teacher-scored training records when `--teacher` is set.
    #[arg(long)]
    pub teacher_cache: Option<PathBuf>,
    /// Optional interpolation weight blending relative `base_scores` into computed teacher scores
    /// (`0.0` = pure teacher LM, `0.35` = `0.35 * base + 0.65 * teacher`).
    #[arg(long, default_value_t = 0.0)]
    pub teacher_base_blend: f32,
    /// Residual weight added from optional `base_scores` (`0.0` disables).
    #[arg(long, default_value_t = 0.0)]
    pub base_score_weight: f32,
    /// Learning-rate multiplier applied to the fresh scalar `score_head.*` parameters.
    #[arg(long, default_value_t = 1.0)]
    pub head_lr_mult: f32,
    /// Fraction of total training steps (`0.0..=1.0`) to train in BF16 before enabling QAT STE.
    #[arg(long, default_value_t = 0.0)]
    pub qat_start_frac: f32,
    /// Fraction of total training steps (`0.0..=0.5`) used for linear LR warmup.
    #[arg(long, default_value_t = 0.05)]
    pub warmup_frac: f32,
    /// Optional Group-STE QAT bit width (`4` or `8`).
    #[arg(long)]
    pub qat_bits: Option<u32>,
    /// Group-STE QAT group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub qat_group_size: u32,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Print static plan without allocating GPU memory and exit.
    #[arg(long)]
    pub plan: bool,
    /// Print static plan as JSON without allocating GPU memory and exit.
    #[arg(long)]
    pub plan_json: bool,
    /// Validate config and print plan without running training.
    #[arg(long)]
    pub dry_run: bool,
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
    /// GPU micro-batch size (`auto` runs a 2-step preflight probe with OOM backoff, or supply a
    /// positive integer).
    #[arg(long, default_value = "auto")]
    pub micro_batch: String,
    /// Token budget per packed varlen micro-batch (`auto` derives from probed micro-batch & seq
    /// length, `0` disables packing, or supply a token count).
    #[arg(long, default_value = "auto")]
    pub pack_tokens: String,
    /// Activation checkpointing mode (`auto`, `off`, `selective`, `full`, or `every:<K>`).
    #[arg(long, default_value = "auto")]
    pub checkpointing: String,
    /// Disable whole-step CUDA Graph capture/replay (forces eager kernel submission for
    /// debugging).
    #[arg(long)]
    pub no_cuda_graph: bool,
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
    /// Target deployment profile (`cloud_bf16`, `adapter`, `edge_q4`, `edge_q8`) used by the
    /// smart method advisor to pick between QLoRA, Full-FT, and Group-STE QAT.
    #[arg(long, default_value = "cloud_bf16")]
    pub deployment: String,
    /// Optional online teacher model for automatic 1 MiB Top-K KL distillation.
    #[arg(long)]
    pub teacher: Option<String>,
    /// Optional offline pre-extracted teacher Top-K cache JSONL for 1 MiB distillation.
    #[arg(long)]
    pub teacher_cache: Option<PathBuf>,
    /// Execution compute target (`auto`, `local`, `colt[:GPU]`, `ssh:<host>[:<dir>]`, or
    /// `worker:<http-url>`). `auto` runs locally when VRAM fits and offloads seamlessly otherwise.
    #[arg(long, default_value = "auto")]
    pub compute: String,
    /// Print auto-detected dataset type and hyperparameter plan without loading GPU weights.
    #[arg(long)]
    pub dry_run: bool,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Arguments for `tensa train run --config train.yaml`.
#[derive(Debug, Args)]
pub struct TrainRunConfigArgs {
    /// Path to a YAML or JSON training recipe file (v1 auto-migrates silently to v2).
    #[arg(long, short)]
    pub config: PathBuf,
    /// Print static VRAM/step/time plan or dry-run without allocating GPU memory.
    #[arg(long)]
    pub dry_run: bool,
    /// Emit resolved `TrainRecipeV2` plan as JSON without allocating GPU memory.
    #[arg(long)]
    pub plan_json: bool,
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
