//! Dataset inspection, packing, synthesis, and evaluation CLI runners (`tensa data`, `tensa eval`).
#![forbid(unsafe_code)]
#[allow(unused_imports)]
use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

#[allow(unused_imports)]
use anyhow::{Context, Result, bail};
#[allow(unused_imports)]
use clap::{Args, Subcommand};
#[allow(unused_imports)]
use tensa_core::Backend;
#[allow(unused_imports)]
use tensa_lm_train::{
    self, AdvantageMode as LmAdvantageMode, BaseQuantMode as LmQuantMode,
    LoraTarget as LmLoraTarget, *,
};

#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::{
    hf_hub_io::{PushHubOptions, push_to_hf_hub_blocking, require_hf_token, resolve_dataset_input},
    hub::DEFAULT_HF_ENDPOINT,
    train_ops::{TrainRunGuard, TrainRunStore, probe_local_vram_budget_bytes},
};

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
        let msg = format!(
            "\nCleaned JSONL -> {} (kept {}/{}, removed {} duplicate + {} malformed + {} overlong)",
            fix_out.display(),
            summary.kept_rows,
            summary.input_rows,
            summary.removed_duplicates,
            summary.removed_malformed,
            summary.removed_truncated,
        );
        if args.json {
            let mut err = io::stderr().lock();
            writeln!(err, "{msg}")?;
        } else {
            writeln!(out, "{msg}")?;
        }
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
