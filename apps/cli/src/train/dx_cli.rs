//! CLI runners for Wave 3 single-GPU DX commands (`tensa train probe` & `tensa train
//! export-gguf`, `clade:DES-560`, `clade:PLAN-131` Phase 3.4).
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout)]

use std::{path::PathBuf, str::FromStr, sync::Arc};

use anyhow::{Context, Result, bail};
use clap::Args;
use tensa_core::Backend;
use tensa_lm_train::{
    CausalLmModel, CausalLoraConfig, CausalLoraTrainer, GgufExportConfig, GgufQuantType,
    PreFlightProbeConfig, export_safetensors_to_gguf, load_sft_dataset, run_preflight_probe,
};

use super::{parse_lm_quant, resolve_causal_lm_dir};
use crate::hf_hub_io::resolve_dataset_input;

/// Arguments for `tensa train probe` (2-step physical GPU/CPU micro-probe + optional LR finder).
#[derive(Debug, Args)]
pub struct TrainProbeArgs {
    /// Local HuggingFace checkpoint directory or cached preset.
    #[arg(long)]
    pub model: String,
    /// SFT dataset path (`jsonl`, `parquet`, `csv`, or HF dataset).
    #[arg(long)]
    pub data: PathBuf,
    /// Base quantization (`bf16`, `q8`, `q4`, or `dynamic_q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// LoRA rank `r`.
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// Initial micro-batch size to test (automatically halved on OOM).
    #[arg(long, default_value_t = 4)]
    pub micro_batch: usize,
    /// Maximum sequence length in tokens.
    #[arg(long, default_value_t = 512)]
    pub max_seq_len: usize,
    /// Also execute a geometric LR range scan (`1e-6 .. 5e-3`) to recommend peak learning rate.
    #[arg(long)]
    pub lr_finder: bool,
    /// Print raw JSON report instead of formatted summary.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `tensa train export-gguf` (pure-Rust zero-Python GGUF v3 binary export).
#[derive(Debug, Args)]
pub struct TrainExportGgufArgs {
    /// Source HuggingFace checkpoint directory (`config.json` + `*.safetensors`).
    #[arg(long)]
    pub model: PathBuf,
    /// Destination `.gguf` file path.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Quantization format (`f16`, `q8_0`, or `q4_0`).
    #[arg(long, default_value = "q8_0")]
    pub quant: String,
    /// Optional human-readable model name written to `general.name`.
    #[arg(long)]
    pub name: Option<String>,
    /// Print raw JSON report instead of formatted summary.
    #[arg(long)]
    pub json: bool,
}

/// Executes `tensa train probe`.
///
/// # Errors
/// Propagates model/dataset load or GPU probe failures.
#[allow(clippy::cast_precision_loss)]
pub fn run_train_probe(args: TrainProbeArgs) -> Result<()> {
    if args.rank == 0 || args.micro_batch == 0 || args.max_seq_len < 16 {
        bail!("--rank, --micro-batch must be >= 1 and --max-seq-len >= 16");
    }
    let quant_mode = parse_lm_quant(&args.quant, args.group_size)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for probe")?,
    );
    let model = Arc::new(CausalLmModel::load_with_quant(
        Arc::clone(&backend),
        &model_dir,
        quant_mode,
    )?);
    let eos = model.config().eos_token_ids.first().copied();
    let examples = load_sft_dataset(
        &data_path,
        model.tokenizer(),
        model.chat_template(),
        eos,
        args.max_seq_len,
    )?;
    let total_tokens: usize = examples.iter().map(|e| e.input_ids.len()).sum();
    let sample_cap = examples.len().min(args.micro_batch.max(4));
    let mut trainer = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: args.rank,
            alpha: (args.rank * 2) as f32,
            optimizer_8bit: true,
            ..CausalLoraConfig::default()
        },
    )?;
    let report = run_preflight_probe(
        &mut trainer,
        &examples[..sample_cap],
        &PreFlightProbeConfig {
            initial_micro_batch: args.micro_batch,
            probe_steps: 2,
            run_lr_finder: args.lr_finder,
            total_dataset_tokens: total_tokens,
            ..PreFlightProbeConfig::default()
        },
    )?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Pre-flight 2-step probe complete on {}:",
            backend.device_name()
        );
        println!(
            "  Safe micro_batch : {} (OOM backoffs: {})",
            report.recommended_micro_batch, report.oom_backoffs
        );
        println!("  Initial loss     : {:.4}", report.initial_loss);
        println!(
            "  Measured speed   : {:.1} tok/s ({:.1} ms/step)",
            report.measured_tok_per_sec, report.mean_step_ms
        );
        println!(
            "  Est. 1-epoch ETA : {:.1}s ({} total tokens)",
            report.estimated_epoch_secs, total_tokens
        );
        if let Some(lr) = report.recommended_lr {
            println!(
                "  Recommended LR   : {:.2e} ({} scan points)",
                lr,
                report.lr_curve.len()
            );
        }
    }
    Ok(())
}

/// Executes `tensa train export-gguf`.
///
/// # Errors
/// Propagates GGUF export or validation failures.
#[allow(clippy::cast_precision_loss)]
pub fn run_train_export_gguf(args: TrainExportGgufArgs) -> Result<()> {
    let quant = GgufQuantType::from_str(&args.quant)?;
    let report = export_safetensors_to_gguf(&GgufExportConfig {
        model_dir: args.model,
        out_file: args.out,
        quant,
        model_name: args.name,
    })?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let mib = (report.total_bytes as f64) / (1024.0 * 1024.0);
        println!(
            "Exported GGUF v3 ({}, {}) -> `{}` ({:.2} MiB, {} tensors: {} quantized / {} \
             unquantized)",
            report.architecture,
            report.quant,
            report.out_file,
            mib,
            report.tensor_count,
            report.quantized_tensors,
            report.unquantized_tensors,
        );
        println!("  BLAKE3: {}", report.blake3_hex);
    }
    Ok(())
}
