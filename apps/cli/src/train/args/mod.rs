//! CLI argument definitions for `tensa train` subcommands.
#![forbid(unsafe_code)]

mod decider;
mod lm;
mod vlm;
mod workflows;

use std::path::PathBuf;

use clap::{Args, Subcommand};
pub use decider::*;
pub use lm::*;
pub use vlm::*;
pub use workflows::*;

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
    /// [Vision-Language / VLM] Fine-tune multimodal VLMs (`Qwen2.5-VL`, `Qwen3-VL`, `Gemma3`,
    /// `Pixtral/LLaVA`) with per-submodule policies (`vision`, `projector`, `llm`), `BF16` /
    /// `FP8` / `Q4`/`Q8` QLoRA / Group-STE QAT, and sealed `tensa.artifact/1` export.
    VlmSft(TrainVlmSftArgs),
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
