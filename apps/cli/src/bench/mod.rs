//! Native zero-Python GPU benchmark suite (`tensa bench serve` & `tensa bench batch`).
#![forbid(unsafe_code)]

mod batch;
mod report;
mod serve;

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand, ValueEnum};

use crate::{
    GIB,
    daemon_guard::{DaemonGuardPolicy, estimate_local_model_bytes, guard_local_gpu_load},
};

/// Top-level arguments for `tensa bench`.
#[derive(Debug, Args)]
pub(crate) struct BenchArgs {
    #[command(subcommand)]
    pub(crate) command: BenchCommand,
}

/// Subcommands under `tensa bench`.
#[derive(Debug, Subcommand)]
pub(crate) enum BenchCommand {
    /// Benchmark a live OpenAI-compatible HTTP/SSE server (`tensa serve`, vLLM, SGLang, etc.)
    /// across concurrent SamePrompt, Distinct, Long-Context, and VLM workloads.
    Serve(Box<BenchServeArgs>),
    /// Benchmark offline high-concurrency throughput directly on `ContinuousBatchEngine` using
    /// deterministic distinct prompts.
    Batch(Box<BenchBatchArgs>),
}

/// Workload suite selector for `tensa bench serve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum BenchMode {
    /// Run SamePrompt, Distinct, and Long-Context (`long_cold` + `long_warm`) benchmarks.
    All,
    /// Run barrier-synchronized SamePrompt prefix-cache concurrency sweeps only.
    Same,
    /// Run barrier-synchronized Distinct prompt concurrency sweeps only.
    Distinct,
    /// Run ~6.5K-token cold and warm prefix-hit long-context benchmarks only.
    Long,
    /// Run a multimodal image+text VLM streaming benchmark only.
    Vlm,
}

/// Arguments for `tensa bench serve`.
#[derive(Debug, Args)]
pub(crate) struct BenchServeArgs {
    /// Target model ID advertised by the server.
    #[arg(long)]
    pub(crate) model: String,
    /// Comma-separated concurrency batch sizes for `same` and `distinct` sweeps.
    #[arg(long, default_value = "1,4,8,16,32")]
    pub(crate) batches: String,
    /// Maximum newly generated tokens per request.
    #[arg(long, default_value_t = 128)]
    pub(crate) max_tokens: usize,
    /// Benchmark workload mode (`all`, `same`, `distinct`, `long`, or `vlm`).
    #[arg(long, value_enum, default_value_t = BenchMode::All)]
    pub(crate) mode: BenchMode,
    /// Number of unmeasured warmup requests before timing begins.
    #[arg(long, default_value_t = 1)]
    pub(crate) warmup: usize,
    /// Sampling temperature (`0.0` = greedy).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) temperature: f32,
    /// Optional Bearer API key for authenticated OpenAI-compatible servers.
    #[arg(long, env = "TENSA_API_KEY", hide_env_values = true)]
    pub(crate) api_key: Option<String>,
    /// Optional JSON output path for the structured benchmark report.
    #[arg(long)]
    pub(crate) json_out: Option<PathBuf>,
    /// Optional baseline JSON report path to compute `+X.X%` / `-X.X%` deltas against.
    #[arg(long)]
    pub(crate) baseline: Option<PathBuf>,
}

/// Arguments for `tensa bench batch`.
#[derive(Debug, Args)]
pub(crate) struct BenchBatchArgs {
    /// Local Hugging Face checkpoint directory, preset, or Hub `owner/repo` ID.
    #[arg(long)]
    pub(crate) model: String,
    /// Number of deterministic distinct prompts to generate and evaluate.
    #[arg(long, default_value_t = 128)]
    pub(crate) num_prompts: usize,
    /// Maximum newly generated tokens per prompt.
    #[arg(long, default_value_t = 128)]
    pub(crate) max_tokens: usize,
    /// Model weight precision (`bf16`, `q8`, `q4`, or `dynamic_q4`).
    #[arg(long, default_value = "bf16")]
    pub(crate) dtype: String,
    /// Quantization group size when `--dtype` is `q8`, `q4`, or `dynamic_q4`.
    #[arg(long, default_value_t = 64)]
    pub(crate) group_size: u32,
    /// Physical paged KV-cache precision (`bf16` or `fp8`).
    #[arg(long, default_value = "fp8")]
    pub(crate) kv_dtype: String,
    /// Optional maximum concurrent sequences override (`1..=1024`).
    #[arg(long)]
    pub(crate) max_num_seqs: Option<usize>,
    /// Optional maximum total sequence length override.
    #[arg(long)]
    pub(crate) max_model_len: Option<usize>,
    /// Fraction of GPU memory allocated to model + paged KV pool (`0.05..=0.98`).
    #[arg(long, default_value_t = 0.88)]
    pub(crate) gpu_memory_utilization: f32,
    /// Compute device (`auto`, `cpu`, `metal`, or `cuda`).
    #[arg(long, default_value = "auto")]
    pub(crate) device: String,
    /// Optional JSON output path for the structured benchmark report.
    #[arg(long)]
    pub(crate) json_out: Option<PathBuf>,
    /// Optional baseline JSON report path to compute `+X.X%` / `-X.X%` deltas against.
    #[arg(long)]
    pub(crate) baseline: Option<PathBuf>,
}

/// Parses a comma-separated list of positive batch sizes (e.g. `"1,4,8,16,32"`).
pub(crate) fn parse_batches_csv(raw: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: usize = trimmed
            .parse()
            .with_context(|| format!("invalid batch size `{trimmed}` in --batches"))?;
        if val == 0 || val > 1024 {
            bail!("batch size `{val}` must be in 1..=1024");
        }
        out.push(val);
    }
    if out.is_empty() {
        bail!("--batches must contain at least one batch size");
    }
    Ok(out)
}

/// Dispatches `tensa bench <serve|batch>`.
pub(crate) async fn run_bench(
    url: &str,
    args: BenchArgs,
    guard_policy: DaemonGuardPolicy,
) -> Result<()> {
    match args.command {
        BenchCommand::Serve(serve_args) => serve::run_bench_serve(url, *serve_args).await,
        BenchCommand::Batch(batch_args) => {
            if !batch_args.device.eq_ignore_ascii_case("cpu") {
                let est = estimate_local_model_bytes(
                    Some(&batch_args.model),
                    Some(&batch_args.dtype),
                    2 * GIB,
                );
                guard_local_gpu_load("bench batch", est, guard_policy).await?;
            }
            let baseline = report::load_baseline(batch_args.baseline.as_deref()).await?;
            let json_out = batch_args.json_out.clone();
            let model_name = batch_args.model.clone();
            let metrics = tokio::task::spawn_blocking(move || batch::run_bench_batch(*batch_args))
                .await
                .context("bench batch worker panicked")??;
            let summary = report::render_batch_summary(&metrics, baseline.as_ref());
            {
                use std::io::{self, Write as _};
                let mut out = io::stdout().lock();
                write!(out, "{summary}")?;
            }
            if let Some(ref path) = json_out {
                let report = report::BenchReport {
                    kind: "batch".to_owned(),
                    model: model_name,
                    url: None,
                    cases: Vec::new(),
                    batch: Some(metrics),
                };
                report::write_report_json(path, &report).await?;
                use std::io::{self, Write as _};
                let mut out = io::stdout().lock();
                writeln!(out, "\nWrote JSON report to {}", path.display())?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_and_validate_batches_csv() {
        assert_eq!(
            parse_batches_csv("1,4,8,16,32").expect("valid csv"),
            vec![1, 4, 8, 16, 32]
        );
        assert_eq!(parse_batches_csv(" 2 , 6 ").expect("spaces"), vec![2, 6]);
        assert!(parse_batches_csv("").is_err());
        assert!(parse_batches_csv("0,4").is_err());
        assert!(parse_batches_csv("2048").is_err());
        assert!(parse_batches_csv("abc").is_err());
    }
}
