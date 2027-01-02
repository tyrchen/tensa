//! CLI argument definitions for merge, ASR, reranker, auto, recipe, sweep, init, and runs
//! subcommands.
#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::Args;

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
    /// Default Group-STE QAT bit-width (`2`, `3`, `4`, `6`, or `8`) used when a submodule uses
    /// `qat` and no per-submodule override is provided.
    #[arg(long, default_value_t = 4)]
    pub qat_bits: u32,
    /// Optional encoder/projector QAT bit-width override (e.g. `8` for `a8e8d4`).
    #[arg(long)]
    pub encoder_qat_bits: Option<u32>,
    /// Optional tied `embed_tokens`/`lm_head` QAT bit-width override (e.g. `8` for `a8e8d4`).
    #[arg(long)]
    pub embed_qat_bits: Option<u32>,
    /// Optional LLM decoder QAT bit-width override (e.g. `4` for `a8e8d4`).
    #[arg(long)]
    pub llm_qat_bits: Option<u32>,
    /// Group-STE QAT group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub qat_group_size: u32,
    /// Global optimizer step at which delayed STE QAT activates (`0` = immediate).
    #[arg(long, default_value_t = 0)]
    pub qat_start_step: u64,
    /// Relative LR multiplier for audio encoder parameters.
    #[arg(long, default_value_t = 1.0)]
    pub encoder_lr_scale: f32,
    /// Relative LR multiplier for cross-modal projector parameters.
    #[arg(long, default_value_t = 2.0)]
    pub projector_lr_scale: f32,
    /// Relative LR multiplier for LLM decoder/embedding parameters.
    #[arg(long, default_value_t = 1.0)]
    pub llm_lr_scale: f32,
    /// Optional frozen multimodal `AuT` teacher model directory for online Top-K logit KD.
    #[arg(long)]
    pub teacher_model: Option<PathBuf>,
    /// Optional LoRA adapter path folded into `--teacher-model` in FP32 before distillation.
    #[arg(long)]
    pub teacher_lora: Option<PathBuf>,
    /// Online teacher Top-K KL distillation weight (`(1 - kd_kl_coef) * CE + kd_kl_coef * T^2 *
    /// KL`).
    #[arg(long, default_value_t = 0.0)]
    pub kd_kl_coef: f32,
    /// Top-K vocabulary width for online teacher logit distillation.
    #[arg(long, default_value_t = 64)]
    pub kd_topk: usize,
    /// Softmax temperature `T > 0` for online teacher logit distillation.
    #[arg(long, default_value_t = 2.0)]
    pub kd_temp: f32,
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
    /// Export dtype for clean unwrapped full/QAT `model.safetensors` (`f16`, `bf16`, or `f32`).
    #[arg(long, default_value = "f16")]
    pub export_dtype: String,
    /// Training epochs.
    #[arg(long, default_value_t = 30)]
    pub epochs: usize,
    /// Micro-batch size (utterances processed jointly per forward/backward pass with
    /// length-bucketed batching; default `1`).
    #[arg(long, default_value_t = 1)]
    pub batch_size: usize,
    /// Gradient accumulation micro-steps per optimizer step (`1` = update every micro-batch).
    #[arg(long, default_value_t = 1)]
    pub grad_accum: usize,
    /// Enable per-layer activation gradient checkpointing across AudioTower and Decoder layers
    /// (default `true`; pass `--no-grad-checkpoint` or `--grad-checkpoint=false` to disable).
    #[arg(
        long,
        default_value_t = true,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        overrides_with = "no_grad_checkpoint"
    )]
    pub grad_checkpoint: bool,
    /// Disable per-layer activation gradient checkpointing.
    #[arg(long, default_value_t = false)]
    pub no_grad_checkpoint: bool,
    /// Use GPU-native 8-bit blockwise quantized AdamW optimizer states (~4x lower optimizer VRAM;
    /// default `true`; pass `--no-adamw-8bit` or `--adamw-8bit=false` for FP32 AdamW states).
    #[arg(
        long,
        default_value_t = true,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        overrides_with = "no_adamw_8bit"
    )]
    pub adamw_8bit: bool,
    /// Disable 8-bit quantized AdamW optimizer states (use FP32 m/v moments).
    #[arg(long, default_value_t = false)]
    pub no_adamw_8bit: bool,
    /// Optional maximum optimizer steps cap across all epochs.
    #[arg(long)]
    pub max_steps: Option<usize>,
    /// Linear LR warmup optimizer steps before cosine decay (`0` disables).
    #[arg(long, default_value_t = 0)]
    pub warmup_steps: usize,
    /// Emit step-level `@@colt-metric` progress every `N` optimizer steps.
    #[arg(long, default_value_t = 10)]
    pub log_every: usize,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 3e-3)]
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 1e-2)]
    pub weight_decay: f32,
    /// Global L2 gradient clip norm (`<= 0` disables).
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f32,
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
    /// Optional first-class training precision (`bf16`, `fp8`, `q8`, or `q4`).
    #[arg(long)]
    pub precision: Option<String>,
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
