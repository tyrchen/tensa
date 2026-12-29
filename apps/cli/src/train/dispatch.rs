//! CLI commands for immutable artifact verification (`tensa train verify-artifact`),
//! production trace import (`tensa train trace-import`), standalone 1 MiB distillation
//! (`tensa train distill`), pull-based single-GPU worker (`tensa train worker`), and seamless
//! local-to-cloud `--compute` dispatch (`clade:DES-553` §§1-4, `clade:PLAN-126` Phases 1-4).
#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use clap::Args;
use tensa_lm_train::{
    ArtifactVerifyOptions, ChatTemplate, ComputeTarget, DeploymentTarget, LossTermSpecV2,
    QatModuleRule, QatModuleSpec, QatRecipe, QatRuleAction, ResolvedComputePlan, SmartTrainAdvisor,
    SmartTrainRecommendation, SmartTrainRequest, TeacherSpecV2, TraceImportConfig, TrainMethodV2,
    TrainRecipeV2, format_colt_metric_line, import_production_traces, render_colt_queue_spec,
    resolve_compute_target, sha256_hex_file, verify_artifact_dir,
};

use super::{distill::run_train_distill_v2, resolve_causal_lm_dir};

/// Arguments for `tensa train verify-artifact <DIR>`.
#[derive(Debug, Args)]
pub struct TrainVerifyArtifactArgs {
    /// Path to the exported artifact directory to verify.
    pub dir: PathBuf,
    /// Optional base model directory or preset to verify chat template probe and tokenizer match.
    #[arg(long)]
    pub model: Option<String>,
    /// Require `tensa_artifact.json` (fail on legacy directories without a manifest).
    #[arg(long)]
    pub strict: bool,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `tensa train trace-import`.
#[derive(Debug, Args)]
pub struct TrainTraceImportArgs {
    /// Input JSONL file containing OpenAI-compatible or `tensa serve` production trace logs.
    #[arg(long, short)]
    pub input: PathBuf,
    /// Output directory where clean `train.jsonl` and zero-leakage `eval.jsonl` will be written.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Minimum numeric rating / score to retain (inclusive).
    #[arg(long)]
    pub min_rating: Option<f64>,
    /// Maximum response latency in milliseconds to retain.
    #[arg(long)]
    pub max_latency_ms: Option<f64>,
    /// Fraction of clean traces reserved for held-out evaluation (`0.0..=0.5`).
    #[arg(long, default_value_t = 0.1)]
    pub eval_fraction: f64,
    /// Optional cap on total imported clean records.
    #[arg(long)]
    pub max_records: Option<usize>,
    /// Deterministic split seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Emit JSON report.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `tensa train distill` (standalone 1 MiB chunked Top-K KL distillation).
#[derive(Debug, Args)]
pub struct TrainDistillArgs {
    /// Student model checkpoint directory, preset, or HF `owner/repo`.
    #[arg(long)]
    pub model: String,
    /// Optional online teacher model directory, preset, or HF `owner/repo`.
    #[arg(long)]
    pub teacher: Option<String>,
    /// Optional independent weight quantization for online teacher (`bf16`, `q8`, `q4`,
    /// `dynamic_q4`). Defaults to inheriting student `model.quant`.
    #[arg(long)]
    pub teacher_quant: Option<String>,
    /// Optional independent quantization group size for online teacher (`32`, `64`, `128`).
    #[arg(long)]
    pub teacher_group_size: Option<u32>,
    /// Optional offline pre-extracted teacher Top-K logprobs JSONL cache.
    #[arg(long)]
    pub teacher_cache: Option<PathBuf>,
    /// Training dataset JSONL / Parquet / HF dataset URI.
    #[arg(long)]
    pub data: PathBuf,
    /// Output directory for the distilled student checkpoint + `tensa_artifact.json`.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Top-K teacher probabilities retained per token (`1..=128`).
    #[arg(long, default_value_t = 32)]
    pub top_k: usize,
    /// Distillation softmax temperature `T > 0`.
    #[arg(long, default_value_t = 2.0)]
    pub temperature: f32,
    /// KL loss weight (`alpha`).
    #[arg(long, default_value_t = 0.5)]
    pub alpha: f32,
    /// Hard-label SFT CE weight (`1 - alpha` when omitted).
    #[arg(long)]
    pub ce_weight: Option<f32>,
    /// Target constant for optional self-normalized partition-function regularizer (`log Z`
    /// anchor, Andreas & Klein 2015).
    #[arg(long, default_value_t = 0.0)]
    pub log_z_target: f32,
    /// Weight on optional `log Z` anchor regularizer (`0.0` disables).
    #[arg(long, default_value_t = 0.0)]
    pub log_z_weight: f32,
    /// Number of training epochs.
    #[arg(long, default_value_t = 1)]
    pub epochs: usize,
    /// Effective mini-batch size.
    #[arg(long, default_value_t = 4)]
    pub batch: usize,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 5e-5)]
    pub lr: f32,
    /// Maximum sequence length in tokens.
    #[arg(long, default_value_t = 1024)]
    pub max_seq_len: usize,
    /// Optional Group-STE QAT bit width (`4` or `8`) for bit-exact quantized student export.
    #[arg(long)]
    pub qat_bits: Option<u32>,
    /// QAT group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub qat_group_size: u32,
    /// Export bit-exact quantized MLX-affine student weights when `--qat-bits` is set.
    #[arg(long)]
    pub export_quantized: bool,
    /// Enable FP8 mixed-precision matmul execution when supported by the GPU.
    #[arg(long)]
    pub fp8: bool,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Arguments for `tensa train worker` (pull-based single-GPU training worker daemon).
#[derive(Debug, Args)]
pub struct TrainWorkerArgs {
    /// Control-plane `tensa-server` base URL (e.g. `http://127.0.0.1:8420`).
    #[arg(long)]
    pub server: String,
    /// Worker identifier (defaults to hostname + PID).
    #[arg(long)]
    pub worker_id: Option<String>,
    /// Polling interval in seconds when idle.
    #[arg(long, default_value_t = 5)]
    pub poll_secs: u64,
    /// Exit cleanly after completing a single leased task (useful for ephemeral/spot GPUs).
    #[arg(long)]
    pub once: bool,
}

/// Parses a deployment target string (`cloud_bf16`, `adapter`, `edge_q4`, `edge_q8`).
///
/// # Errors
/// Returns an error for unrecognized target strings.
pub fn parse_deployment_target(raw: &str) -> Result<DeploymentTarget> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "cloud_bf16" | "cloud" | "bf16" => Ok(DeploymentTarget::CloudBf16),
        "adapter" | "lora" | "qlora" => Ok(DeploymentTarget::Adapter),
        "edge_q4" | "q4" | "edge" => Ok(DeploymentTarget::EdgeQ4),
        "edge_q8" | "q8" => Ok(DeploymentTarget::EdgeQ8),
        other => bail!(
            "invalid --deployment `{other}`: expected `cloud_bf16`, `adapter`, `edge_q4`, or \
             `edge_q8`"
        ),
    }
}

/// Detects whether the optional external `colt` GPU scheduler CLI is available on `PATH`.
#[allow(clippy::disallowed_types)]
#[must_use]
pub fn is_colt_cli_available() -> bool {
    Command::new("colt")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Executes `tensa train verify-artifact`.
#[allow(clippy::disallowed_methods)]
pub fn run_train_verify_artifact(args: TrainVerifyArtifactArgs) -> Result<()> {
    let mut opts = ArtifactVerifyOptions {
        strict: args.strict,
        ..ArtifactVerifyOptions::default()
    };
    if let Some(ref model_spec) = args.model {
        let model_dir = resolve_causal_lm_dir(model_spec)?;
        opts.expected_template = Some(ChatTemplate::load_from_dir(&model_dir));
        let tok = model_dir.join("tokenizer.json");
        if tok.is_file() {
            opts.expected_tokenizer_sha256 = Some(sha256_hex_file(&tok)?.0);
        }
        if let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json"))
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(mt) = val.get("model_type").and_then(serde_json::Value::as_str)
        {
            opts.expected_model_type = Some(mt.to_owned());
        }
    }

    let report = verify_artifact_dir(&args.dir, &opts)?;
    let mut out = io::stdout().lock();
    if args.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
    } else {
        writeln!(
            out,
            "tensa artifact verify | PASS | dir={} | schema={} | kind={:?} | files={} | \
             probe_verified={} | tokenizer_verified={}",
            args.dir.display(),
            report.schema.as_deref().unwrap_or("legacy"),
            report.kind,
            report.files_checked,
            report.probe_verified,
            report.tokenizer_verified,
        )?;
        for w in &report.warnings {
            writeln!(out, "  warn: {w}")?;
        }
    }
    Ok(())
}

/// Executes `tensa train trace-import`.
pub fn run_train_trace_import(args: TrainTraceImportArgs) -> Result<()> {
    let report = import_production_traces(
        &args.input,
        &args.out,
        &TraceImportConfig {
            min_rating: args.min_rating,
            max_latency_ms: args.max_latency_ms,
            require_ok_status: true,
            reject_secrets: true,
            eval_fraction: args.eval_fraction,
            seed: args.seed,
            max_records: args.max_records,
        },
    )?;
    let mut out = io::stdout().lock();
    if args.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
    } else {
        writeln!(
            out,
            "tensa train trace-import | input={} | lines={} -> train={} eval={} (dedup={}, \
             filtered_quality={}, secrets_rejected={}, malformed={})",
            args.input.display(),
            report.total_lines,
            report.train_examples,
            report.eval_examples,
            report.deduplicated,
            report.filtered_quality,
            report.rejected_secrets,
            report.skipped_malformed,
        )?;
        writeln!(out, "  train: {}", report.train_path)?;
        writeln!(out, "  eval : {}", report.eval_path)?;
        writeln!(
            out,
            "\nNext step:\n  tensa train auto --data {} --eval-data {} --out ./out-tuned",
            report.train_path, report.eval_path
        )?;
    }
    Ok(())
}

/// Executes standalone `tensa train distill` by building a validated [`TrainRecipeV2`] and
/// running the 1 MiB chunked Top-K KL distillation engine.
pub fn run_train_distill_cli(args: TrainDistillArgs) -> Result<()> {
    if args.teacher.is_none() && args.teacher_cache.is_none() {
        bail!(
            "tensa train distill requires either `--teacher <MODEL>` or `--teacher-cache <JSONL>`"
        );
    }
    let ce_w = args
        .ce_weight
        .unwrap_or_else(|| (1.0 - args.alpha).max(0.0));
    let mut loss_terms = vec![LossTermSpecV2::ChunkedTopkKd {
        weight: args.alpha,
        temperature: args.temperature,
        top_k: args.top_k,
    }];
    if ce_w > 0.0 {
        loss_terms.push(LossTermSpecV2::SftCce {
            weight: ce_w,
            label_smoothing: 0.0,
            softcap: 0.0,
        });
    }
    if args.log_z_weight > 0.0 {
        loss_terms.push(LossTermSpecV2::LogZAnchor {
            weight: args.log_z_weight,
            target: args.log_z_target,
        });
    }
    let qat = args.qat_bits.map(|bits| QatRecipe {
        default_scheme: Some(QatModuleSpec::mlx_affine(bits, args.qat_group_size)),
        rules: vec![QatModuleRule {
            pattern: "*.weight".to_owned(),
            action: QatRuleAction::Quantize {
                spec: QatModuleSpec::mlx_affine(bits, args.qat_group_size),
            },
        }],
        warmup_steps: 0,
        clip_grad_outside_range: true,
    });
    let mut recipe = TrainRecipeV2 {
        method: TrainMethodV2::Distill,
        ..TrainRecipeV2::default()
    };
    recipe.model.path = args.model.clone();
    recipe.data.train_path = args.data.display().to_string();
    recipe.data.max_seq_len = args.max_seq_len;
    recipe.optimizer.lr = args.lr;
    recipe.precision.dtype = if args.fp8 {
        "fp8".to_owned()
    } else {
        "bf16".to_owned()
    };
    recipe.precision.qat = qat;
    recipe.losses = loss_terms;
    recipe.teacher = Some(TeacherSpecV2 {
        source: args
            .teacher
            .clone()
            .or_else(|| args.teacher_cache.as_ref().map(|p| p.display().to_string()))
            .unwrap_or_default(),
        offline_cache: args.teacher_cache.is_some() && args.teacher.is_none(),
        quant: args.teacher_quant.clone(),
        group_size: args.teacher_group_size,
        top_k: args.top_k,
        temperature: args.temperature,
        vocab_map_path: None,
        subspace_weights_path: None,
    });
    recipe.train.out = args.out.clone();
    recipe.train.epochs = args.epochs;
    recipe.train.batch = args.batch;
    recipe.train.seed = args.seed;
    recipe.train.export_quantized = args.export_quantized || args.qat_bits.is_some();
    if args.fp8 {
        writeln!(
            io::stdout().lock(),
            "{}",
            format_colt_metric_line(
                "distill_init_fp8",
                0,
                args.epochs,
                None,
                Some(args.lr),
                None
            )
        )?;
    }
    run_train_distill_v2(&recipe, false)
}

/// Computes a smart single-GPU recommendation and resolved compute plan for `tensa train auto`.
pub fn plan_auto_compute(
    req: &SmartTrainRequest,
    compute_raw: &str,
) -> Result<(SmartTrainRecommendation, ResolvedComputePlan)> {
    let target: ComputeTarget = compute_raw.parse()?;
    let rec = SmartTrainAdvisor::recommend(req);
    let colt_ok = is_colt_cli_available();
    let worker_env = std::env::var("TENSA_REMOTE_WORKER_URL").ok();
    let plan = resolve_compute_target(&target, &rec, colt_ok, worker_env.as_deref());
    Ok((rec, plan))
}

/// Dispatches a training job to a remote [`ComputeTarget`] (`ColtQueue`, `Ssh`, or `WorkerServer`).
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn dispatch_remote_training(
    plan: &ResolvedComputePlan,
    model: &str,
    data_path: &Path,
    out_dir: &Path,
    method: &str,
    epochs: usize,
    lr: f32,
) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let recipe_path = out_dir.join("remote_recipe.json");
    let mut recipe = TrainRecipeV2 {
        method: match method {
            "full_ft" | "full" => TrainMethodV2::FullFt,
            "full_qat" | "qat" => TrainMethodV2::FullQat,
            "distill" => TrainMethodV2::Distill,
            "dpo" => TrainMethodV2::Dpo,
            "grpo" => TrainMethodV2::Grpo,
            "asr" => TrainMethodV2::Asr,
            "reranker" => TrainMethodV2::Reranker,
            _ => TrainMethodV2::SftLora,
        },
        ..TrainRecipeV2::default()
    };
    recipe.model.path = model.to_owned();
    recipe.data.train_path = data_path.display().to_string();
    recipe.optimizer.lr = lr;
    recipe.train.out = out_dir.to_path_buf();
    recipe.train.epochs = epochs;
    let recipe_json = serde_json::to_string_pretty(&recipe)?;
    std::fs::write(&recipe_path, &recipe_json)?;

    match &plan.target {
        ComputeTarget::ColtQueue {
            gpu,
            priority,
            group,
        } => {
            let task_id = format!("tensa-{}", uuid::Uuid::new_v4().simple());
            let spec = render_colt_queue_spec(
                &task_id,
                group,
                *priority,
                plan.min_vram_gib,
                &recipe_path,
                out_dir,
            );
            let spec_path = out_dir.join("colt_task.toml");
            std::fs::write(&spec_path, spec)?;
            let mut cmd = Command::new("colt");
            cmd.args(["queue", "submit", "--spec"])
                .arg(&spec_path)
                .args(["--group", group]);
            if let Some(g) = gpu {
                cmd.args(["--gpu", g]);
            }
            let status = cmd
                .status()
                .context("failed to execute `colt queue submit`")?;
            if !status.success() {
                bail!("`colt queue submit` exited with status {status}");
            }
            writeln!(
                io::stdout().lock(),
                "Dispatched remote training task `{task_id}` via `colt queue` (min_vram={} GiB, \
                 output dir `{}`).",
                plan.min_vram_gib,
                out_dir.display()
            )?;
            Ok(())
        }
        ComputeTarget::Ssh { host, remote_dir } => {
            if host.starts_with('-')
                || !remote_dir
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'-' | b'_'))
                || remote_dir.contains("..")
            {
                bail!("unsafe SSH host or remote_dir rejected");
            }
            let remote_recipe = format!("{remote_dir}/remote_recipe.json");
            let status = Command::new("ssh")
                .arg("--")
                .arg(host)
                .arg("mkdir")
                .arg("-p")
                .arg("--")
                .arg(remote_dir)
                .status()
                .with_context(|| format!("failed to contact SSH host `{host}`"))?;
            if !status.success() {
                bail!("SSH preflight to `{host}` failed with {status}");
            }
            let status = Command::new("scp")
                .arg("--")
                .arg(&recipe_path)
                .arg(format!("{host}:{remote_recipe}"))
                .status()
                .context("failed to copy recipe over scp")?;
            if !status.success() {
                bail!("scp upload to `{host}` failed with {status}");
            }
            let status = Command::new("ssh")
                .arg("--")
                .arg(host)
                .arg("tensa")
                .arg("train")
                .arg("run")
                .arg("--config")
                .arg(&remote_recipe)
                .status()
                .context("failed to run remote `tensa train run` over SSH")?;
            if !status.success() {
                bail!("remote SSH training exited with {status}");
            }
            Ok(())
        }
        ComputeTarget::WorkerServer { url } => {
            let endpoint = format!("{}/v1/train/worker/enqueue", url.trim_end_matches('/'));
            let payload = serde_json::json!({
                "method": method,
                "model": model,
                "data": data_path.display().to_string(),
                "out": out_dir.display().to_string(),
                "minVramGib": plan.min_vram_gib,
                "recipe": recipe,
            });
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            let resp_text = rt.block_on(async {
                let client = reqwest::Client::builder()
                    .timeout(Duration::from_secs(30))
                    .build()?;
                let resp = client.post(&endpoint).json(&payload).send().await?;
                let status = resp.status();
                let body = resp.text().await?;
                if !status.is_success() {
                    bail!("worker server returned {status}: {body}");
                }
                Ok::<String, anyhow::Error>(body)
            })?;
            writeln!(
                io::stdout().lock(),
                "Enqueued training task on worker server `{url}`: {resp_text}"
            )?;
            Ok(())
        }
        ComputeTarget::Local | ComputeTarget::Auto | ComputeTarget::Command { .. } => {
            bail!(
                "dispatch_remote_training called with non-remote target {:?}",
                plan.target
            )
        }
    }
}

/// Runs the pull-based single-GPU worker loop (`tensa train worker --server <URL>`).
#[allow(clippy::disallowed_methods)]
pub fn run_train_worker(args: TrainWorkerArgs) -> Result<()> {
    let base = args.server.trim_end_matches('/').to_owned();
    let worker_id = args
        .worker_id
        .unwrap_or_else(|| format!("worker-{}", std::process::id()));
    let vram_gib = crate::train_ops::probe_local_vram_budget_bytes() / (1024 * 1024 * 1024);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()?;

    let reg_url = format!("{base}/v1/train/worker/register");
    rt.block_on(async {
        let resp = client
            .post(&reg_url)
            .json(&serde_json::json!({
                "workerId": worker_id,
                "vramGib": vram_gib.max(8),
                "device": std::env::consts::OS,
            }))
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!("worker registration failed with {status}: {body}");
        }
        Ok::<(), anyhow::Error>(())
    })?;

    writeln!(
        io::stdout().lock(),
        "tensa train worker | id={worker_id} | server={base} | vram={} GiB | polling every {}s",
        vram_gib.max(8),
        args.poll_secs
    )?;

    loop {
        let lease_url = format!("{base}/v1/train/worker/lease");
        let leased: serde_json::Value = rt.block_on(async {
            let resp = client
                .post(&lease_url)
                .json(&serde_json::json!({
                    "workerId": worker_id,
                    "vramGib": vram_gib.max(8),
                }))
                .send()
                .await?;
            let status = resp.status();
            let text = resp.text().await?;
            if !status.is_success() {
                bail!("worker lease failed with {status}: {text}");
            }
            Ok::<serde_json::Value, anyhow::Error>(serde_json::from_str(&text)?)
        })?;

        if let Some(task) = leased.get("task").filter(|t| !t.is_null()) {
            let task_id = task
                .get("taskId")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("leased task missing `taskId`"))?;
            if task_id.is_empty()
                || task_id.len() > 64
                || !task_id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            {
                bail!("server returned unsafe taskId `{task_id}`");
            }
            writeln!(
                io::stdout().lock(),
                "  leased task `{task_id}` -> executing recipe locally"
            )?;
            let recipe_val = task.get("recipe").cloned().unwrap_or_default();
            let tmp_recipe = std::env::temp_dir().join(format!("tensa_worker_{task_id}.json"));
            std::fs::write(&tmp_recipe, serde_json::to_vec_pretty(&recipe_val)?)?;

            // Renew lease every 30s on a background heartbeat thread so long jobs never expire.
            let stop_hb = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let hb_flag = std::sync::Arc::clone(&stop_hb);
            let hb_url = format!("{base}/v1/train/worker/heartbeat");
            let hb_worker = worker_id.clone();
            let hb_task = task_id.to_owned();
            let hb_handle = std::thread::spawn(move || {
                let Ok(hb_rt) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    return;
                };
                let Ok(hb_client) = reqwest::Client::builder()
                    .timeout(Duration::from_secs(15))
                    .build()
                else {
                    return;
                };
                while !hb_flag.load(std::sync::atomic::Ordering::Acquire) {
                    for _ in 0..30 {
                        if hb_flag.load(std::sync::atomic::Ordering::Acquire) {
                            return;
                        }
                        std::thread::sleep(Duration::from_secs(1));
                    }
                    let _ = hb_rt.block_on(
                        hb_client
                            .post(&hb_url)
                            .json(&serde_json::json!({
                                "workerId": hb_worker,
                                "taskId": hb_task,
                                "step": 0,
                            }))
                            .send(),
                    );
                }
            });

            let exec_res = super::recipe::run_train_from_config(super::TrainRunConfigArgs {
                config: tmp_recipe.clone(),
                dry_run: false,
                plan_json: false,
            });
            stop_hb.store(true, std::sync::atomic::Ordering::Release);
            let _ = hb_handle.join();
            let _ = std::fs::remove_file(&tmp_recipe);
            let complete_url = format!("{base}/v1/train/worker/complete");
            let (ok, err_msg) = match exec_res {
                Ok(()) => (true, None),
                Err(e) => (false, Some(e.to_string())),
            };
            rt.block_on(async {
                let resp = client
                    .post(&complete_url)
                    .json(&serde_json::json!({
                        "workerId": worker_id,
                        "taskId": task_id,
                        "succeeded": ok,
                        "error": err_msg,
                    }))
                    .send()
                    .await?;
                let status = resp.status();
                if !status.is_success() {
                    let body = resp.text().await.unwrap_or_default();
                    bail!("worker complete failed with {status}: {body}");
                }
                Ok::<(), anyhow::Error>(())
            })?;
            if args.once {
                break;
            }
        } else {
            if args.once {
                break;
            }
            std::thread::sleep(Duration::from_secs(args.poll_secs.max(1)));
        }
    }
    Ok(())
}
