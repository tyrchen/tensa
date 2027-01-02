//! Unified zero-PyTorch native GPU training CLI (`tensa train`, `tensa data`, `tensa eval`)
//! backed by `tensa-lm-train` and `strands-decider` on Apple Metal / NVIDIA CUDA (`clade:RFC-164`).
#![forbid(unsafe_code)]

mod alignment;
mod args;
mod asr_reranker;
mod auto;
mod cache_topk;
mod data_eval;
mod decider;
mod dispatch;
mod distill;
mod dx_cli;
mod flywheel_cli;
mod lm;
mod merge;
mod recipe;
mod specialized;
mod vlm;

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
};

use alignment::{run_train_dpo, run_train_grpo};
use anyhow::{Context, Result, bail};
pub use args::*;
use asr_reranker::{run_train_asr, run_train_reranker};
use auto::run_train_auto;
use cache_topk::run_train_cache_topk;
pub use data_eval::{DataArgs, EvalArgs, run_data, run_eval};
use decider::cosine_lr;
#[cfg(feature = "decide")]
use decider::{run_train_head, run_train_lora, run_train_rl};
use dispatch::{
    run_train_distill_cli, run_train_trace_import, run_train_verify_artifact, run_train_worker,
};
use distill::run_train_distill_v2;
use dx_cli::{run_train_export_gguf, run_train_probe};
use flywheel_cli::{run_train_audio_flywheel, run_train_eval_gate, run_train_synth_factory};
use lm::{run_train_dus, run_train_full, run_train_full_with_overrides, run_train_sft};
use merge::run_train_merge;
use recipe::{run_train_from_config, run_train_init, run_train_runs, run_train_sweep};
pub use specialized::{LocalLmChatOptions, run_local_lm_chat, run_route};
use specialized::{run_train_cartridge, run_train_router};
use tensa_lm_train::{
    AdvantageMode as LmAdvantageMode, BaseQuantMode as LmQuantMode, CausalLmConfig,
    TrainPlanRequest, count_jsonl_examples, estimate_training_plan,
};

use crate::{
    hf_hub_io::{PushHubOptions, push_to_hf_hub_blocking, require_hf_token},
    hub::DEFAULT_HF_ENDPOINT,
    train_ops::probe_local_vram_budget_bytes,
};

/// Entrypoint for `tensa train`.
pub fn run_train(args: TrainArgs) -> Result<()> {
    let _anomaly_guard = args.detect_anomaly.then(tensa::autograd::detect_anomaly);
    let profile_path = args.profile.clone();
    let prof_guard = profile_path
        .as_ref()
        .map(|_| tensa::ProfilerSessionGuard::start());
    let _root_span = tensa::trace_span(tensa::TraceTrack::Cpu, "tensa_train");
    let run_res = match args.mode {
        TrainMode::Auto(a) => run_train_auto(a),
        TrainMode::Run(a) => run_train_from_config(a),
        TrainMode::Sweep(a) => run_train_sweep(a),
        TrainMode::Init(a) => run_train_init(a),
        TrainMode::Sft(a) => run_train_sft(a),
        TrainMode::Full(a) => run_train_full(a),
        TrainMode::Distill(a) => run_train_distill_cli(a),
        TrainMode::CacheTopk(a) => run_train_cache_topk(a),
        TrainMode::Dus(a) => run_train_dus(a),
        TrainMode::Dpo(a) => run_train_dpo(a),
        TrainMode::Grpo(a) => run_train_grpo(a),
        TrainMode::Router(a) => run_train_router(a),
        TrainMode::Cartridge(a) => run_train_cartridge(a),
        TrainMode::Merge(a) => run_train_merge(a),
        TrainMode::Asr(a) => run_train_asr(a),
        TrainMode::VlmSft(a) => vlm::run_train_vlm_sft(a),
        TrainMode::Reranker(a) => run_train_reranker(a),
        TrainMode::Runs(a) => run_train_runs(a),
        TrainMode::TraceImport(a) => run_train_trace_import(a),
        TrainMode::VerifyArtifact(a) => run_train_verify_artifact(a),
        TrainMode::Worker(a) => run_train_worker(a),
        TrainMode::SynthFactory(a) => run_train_synth_factory(a),
        TrainMode::EvalGate(a) => run_train_eval_gate(a),
        TrainMode::AudioFlywheel(a) => run_train_audio_flywheel(a),
        TrainMode::Probe(a) => run_train_probe(a),
        TrainMode::ExportGguf(a) => run_train_export_gguf(a),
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
    };
    drop(_root_span);
    if let (Some(guard), Some(p)) = (prof_guard, profile_path.as_ref()) {
        let export_res = guard
            .finish_and_export(p)
            .with_context(|| format!("export Perfetto trace to {}", p.display()));
        // Preserve the original training error if both training and trace export fail.
        if run_res.is_ok() {
            export_res?;
        }
    }
    run_res
}

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB_F64: f64 = 1024.0 * 1024.0;

pub fn parse_lm_quant(raw: &str, group_size: u32) -> Result<LmQuantMode> {
    if !matches!(group_size, 32 | 64 | 128) {
        bail!("--group-size must be 32, 64, or 128, got {group_size}");
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" => Ok(LmQuantMode::Bf16),
        "q8" => Ok(LmQuantMode::Q8 { group_size }),
        "q4" => Ok(LmQuantMode::Q4 { group_size }),
        "dynamic_q4" | "dq4" => Ok(LmQuantMode::DynamicQ4 { group_size }),
        other => bail!("invalid --quant `{other}`: expected `bf16`, `q8`, `q4`, or `dynamic_q4`"),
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

fn maybe_print_plan(
    model_dir: &Path,
    data_path: &Path,
    req: &TrainPlanRequest,
    plan_flag: bool,
    plan_json_flag: bool,
) -> Result<bool> {
    if !plan_flag && !plan_json_flag {
        // Preflight exact peak training VRAM (weights + AdamW optimizer + activations + CCE)
        // before opening the model or allocating optimizer states (`clade:RFC-169`).
        if let Ok(cfg) = CausalLmConfig::from_file(&model_dir.join("config.json")) {
            let mut plan_req = req.clone();
            if plan_req.num_examples == 0 {
                plan_req.num_examples = count_jsonl_examples(data_path).unwrap_or(1);
            }
            if let Ok(plan) = estimate_training_plan(&cfg, &plan_req)
                && let Ok(dev) = <tensa::DefaultBackend as tensa_core::Backend>::open()
            {
                tensa_core::SafetensorsRepo::preflight_bytes(
                    &dev,
                    plan.peak_vram_bytes as u64,
                    "tensa train (estimated peak VRAM)",
                )?;
            }
        }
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
