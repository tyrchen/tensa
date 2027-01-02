//! CLI argument definitions for Causal LM training modes (`sft`, `dpo`, `grpo`, `router`,
//! `cartridge`, `full`, `dus`).
#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::Args;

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
    /// First-class training precision (`bf16`, `fp8`, `q8`, `q4`, or `dynamic_q4`). When set,
    /// overrides `--quant` (`fp8` enables Delayed-Scaling FP8 over BF16 base weights).
    #[arg(long)]
    pub precision: Option<String>,
    /// Delayed-Scaling FP8 circular amax history length (`>= 1`, default `16`).
    #[arg(long, default_value_t = 16)]
    pub fp8_amax_history: usize,
    /// Delayed-Scaling FP8 safety margin (`-8..=8`, default `0`).
    #[arg(long, default_value_t = 0)]
    pub fp8_margin: i32,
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
    /// Training precision mode (`bf16`, `fp8`, `mxfp8`, or `nvfp4`).
    #[arg(long, default_value = "bf16")]
    pub precision: String,
    /// Delayed-Scaling FP8 circular amax history length (`>= 1`, default `16`).
    #[arg(long, default_value_t = 16)]
    pub fp8_amax_history: usize,
    /// Delayed-Scaling FP8 safety margin (`-8..=8`, default `0`).
    #[arg(long, default_value_t = 0)]
    pub fp8_margin: i32,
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
