//! CLI argument definitions for `tensa train vlm-sft` (generic multimodal Vision-Language Model
//! SFT / LoRA / QLoRA / Delayed FP8 / Group-STE QAT).
#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::Args;

/// Arguments for `tensa train vlm-sft`.
#[derive(Debug, Args)]
pub struct TrainVlmSftArgs {
    /// Local VLM checkpoint directory (containing `config.json`) or nano preset
    /// (`nano-qwen2.5-vl`, `nano-qwen3-vl`, `nano-gemma3`, `nano-pixtral`).
    #[arg(long)]
    pub model: String,
    /// Multimodal OpenAI/HF JSONL dataset path.
    #[arg(long, alias = "data")]
    pub dataset: PathBuf,
    /// Output directory for the sealed `tensa.artifact/1` VLM adapter/checkpoint bundle.
    #[arg(long, short, alias = "out")]
    pub output: PathBuf,
    /// Optional sandbox root directory for resolving relative image paths in `--dataset`
    /// (defaults to `--dataset`'s parent directory).
    #[arg(long)]
    pub image_root: Option<PathBuf>,
    /// Vision encoder training policy (`frozen`, `lora`, or `full`).
    #[arg(long, default_value = "frozen")]
    pub vision_policy: String,
    /// Cross-modal projector / patch-merger policy (`full`, `lora`, or `frozen`).
    #[arg(long, default_value = "full")]
    pub projector_policy: String,
    /// Causal LM backbone policy (`lora`, `qlora`, `full`, or `fp8`).
    #[arg(long, default_value = "lora")]
    pub llm_policy: String,
    /// Training precision (`bf16`, `fp8`, `q4`, or `q8`).
    #[arg(long, default_value = "bf16")]
    pub precision: String,
    /// Low-rank LoRA adapter rank `r` (`1..=512`).
    #[arg(long, alias = "rank", default_value_t = 16)]
    pub lora_rank: usize,
    /// Low-rank LoRA scaling alpha (defaults to `2 * lora_rank`).
    #[arg(long, alias = "alpha")]
    pub lora_alpha: Option<f32>,
    /// Relative learning-rate multiplier for Vision Tower parameters.
    #[arg(long, default_value_t = 0.1)]
    pub vision_lr_scale: f32,
    /// Relative learning-rate multiplier for Multimodal Projector parameters.
    #[arg(long, default_value_t = 2.0)]
    pub projector_lr_scale: f32,
    /// Relative learning-rate multiplier for Causal LM backbone parameters.
    #[arg(long, default_value_t = 1.0)]
    pub llm_lr_scale: f32,
    /// Optional Group-STE QAT bit-width (`4` or `8`) applied to `full` submodules.
    #[arg(long)]
    pub qat_bits: Option<u32>,
    /// Group-STE QAT / QLoRA quantization group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// Global optimizer step at which delayed Group-STE QAT activates (`0` = immediate).
    #[arg(long, default_value_t = 0)]
    pub qat_start_step: u64,
    /// Number of training epochs.
    #[arg(long, default_value_t = 3)]
    pub epochs: usize,
    /// Gradient accumulation micro-steps per optimizer step.
    #[arg(long, default_value_t = 1)]
    pub grad_accum: usize,
    /// Optional cap on total optimizer steps.
    #[arg(long)]
    pub max_steps: Option<usize>,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 1e-4)]
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 1e-2)]
    pub weight_decay: f32,
    /// Global L2 gradient clip norm (`<= 0` disables).
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f32,
    /// Linear warmup steps before cosine LR decay.
    #[arg(long, default_value_t = 0)]
    pub warmup_steps: usize,
    /// Maximum aligned image area in pixels (`H * W`).
    #[arg(long, default_value_t = 1_048_576)]
    pub max_image_pixels: usize,
    /// Maximum total sequence length in tokens (text + merged visual tokens).
    #[arg(long, default_value_t = 2048)]
    pub max_seq_len: usize,
    /// Maximum images permitted per training example (`1..=16`).
    #[arg(long, default_value_t = 8)]
    pub max_images_per_example: usize,
    /// Enable 8-bit block-quantized AdamW optimizer states.
    #[arg(long, default_value_t = false)]
    pub optim_8bit: bool,
    /// Enable per-layer activation gradient checkpointing across Vision & LLM blocks.
    #[arg(long, default_value_t = false)]
    pub grad_checkpoint: bool,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Emit step progress every `N` optimizer steps.
    #[arg(long, default_value_t = 1)]
    pub log_every: usize,
    /// Emit CTTP v1 `@@colt-metric` JSON lines to stdout on every logged step.
    #[arg(long, default_value_t = false)]
    pub metric_colt: bool,
}
