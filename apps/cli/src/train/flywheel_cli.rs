//! CLI runners for self-evolving flywheel commands (`clade:DES-556`, `clade:PLAN-127`):
//! - `tensa train synth-factory`
//! - `tensa train eval-gate`
//! - `tensa train audio-flywheel`
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout)]

use std::{collections::HashSet, fs, path::PathBuf};

use anyhow::{Context, Result, bail};
use clap::Args;
use tensa_audio_train::{
    AudioRewardWeights, SynthesizedAsrCandidate, TtsRewardGroup, TtsToAsrConfig,
    build_asr_dataset_from_tts, mine_tts_preference_dataset,
};
use tensa_lm_train::{
    SynthFactoryConfig, TaskEvalGateConfig, evaluate_task_gate, load_synth_batches_jsonl,
    load_task_eval_cases_jsonl, run_synth_factory,
};

/// Arguments for `tensa train synth-factory`.
#[derive(Debug, Args)]
pub struct TrainSynthFactoryArgs {
    /// Input JSONL file of Best-of-N `SynthPromptBatch` rows.
    #[arg(long, short)]
    pub input: PathBuf,
    /// Output directory for `sft.jsonl`, `eval.jsonl`, `dpo.jsonl`, `grpo.jsonl`, and
    /// `manifest.json`.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Deterministic verifier spec (`exact`, `contains`, `json`, `json-keys:...`, `regex:...`).
    #[arg(long, default_value = "json")]
    pub verifier: String,
    /// Optional JSON Schema file overriding `--verifier` with strict schema validation.
    #[arg(long)]
    pub schema: Option<PathBuf>,
    /// Semantic cosine deduplication threshold (`0.5..=1.0`).
    #[arg(long, default_value_t = 0.88)]
    pub dedup_threshold: f64,
    /// Minimum score gap between chosen and rejected for DPO pairs (`0.0..=1.0`).
    #[arg(long, default_value_t = 0.25)]
    pub dpo_margin: f64,
    /// Held-out zero-leakage evaluation split fraction (`0.0..=0.5`).
    #[arg(long, default_value_t = 0.1)]
    pub eval_fraction: f64,
    /// Deterministic split seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Emit report as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `tensa train eval-gate`.
#[derive(Debug, Args)]
pub struct TrainEvalGateArgs {
    /// Input JSONL file of `TaskEvalCase` rows (with `baseOutput` and `candidateOutput`).
    #[arg(long, short)]
    pub suite: PathBuf,
    /// Optional training JSONL path to check for train/eval prompt overlap.
    #[arg(long)]
    pub train_prompts: Option<PathBuf>,
    /// Default verifier spec (`exact`, `contains`, `json`, `json-keys:...`, `regex:...`,
    /// `numeric-tol:<eps>`, `wer:<max_wer>`).
    #[arg(long, default_value = "exact")]
    pub verifier: String,
    /// Minimum weighted candidate pass rate required to pass the gate (`0.0..=1.0`).
    #[arg(long, default_value_t = 0.7)]
    pub min_pass_rate: f64,
    /// Maximum allowed regressed cases (`0` = zero-regression strict gate).
    #[arg(long, default_value_t = 0)]
    pub max_regressions: usize,
    /// Optional path to write the JSON gate report.
    #[arg(long, short)]
    pub out: Option<PathBuf>,
    /// Emit report as JSON to stdout.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `tensa train audio-flywheel`.
#[derive(Debug, Args)]
pub struct TrainAudioFlywheelArgs {
    /// Flywheel direction (`tts-to-asr` or `tts-reward-mine`).
    #[arg(long, default_value = "tts-to-asr")]
    pub mode: String,
    /// Input JSONL file (`SynthesizedAsrCandidate` for `tts-to-asr`, `TtsRewardGroup` for
    /// `tts-reward-mine`).
    #[arg(long, short)]
    pub input: PathBuf,
    /// Output directory for clean ASR or TTS SFT/DPO datasets.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Minimum UTMOS quality score for `tts-to-asr` (`1.0..=5.0`).
    #[arg(long, default_value_t = 3.2)]
    pub min_mos: f32,
    /// Held-out eval split fraction for `tts-to-asr` (`0.0..=0.5`).
    #[arg(long, default_value_t = 0.1)]
    pub eval_fraction: f64,
    /// Emit report as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Executes `tensa train synth-factory`.
#[allow(clippy::disallowed_methods)]
pub fn run_train_synth_factory(args: TrainSynthFactoryArgs) -> Result<()> {
    let batches = load_synth_batches_jsonl(&args.input)?;
    let inline_schema = if let Some(ref sp) = args.schema {
        let raw = fs::read_to_string(sp)
            .with_context(|| format!("failed to read schema `{}`", sp.display()))?;
        Some(serde_json::from_str(&raw).context("invalid JSON schema")?)
    } else {
        None
    };
    let cfg = SynthFactoryConfig {
        verifier_spec: args.verifier,
        inline_schema,
        dedup_threshold: args.dedup_threshold,
        dpo_min_margin: args.dpo_margin,
        eval_fraction: args.eval_fraction,
        seed: args.seed,
        ..SynthFactoryConfig::default()
    };
    let rep = run_synth_factory(&batches, &args.out, &cfg)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&rep)?);
    } else {
        println!(
            "Synth Factory complete: {} prompts -> {} dedup, {:.1}% pass | SFT={} Eval={} DPO={} \
             GRPO={} -> {}",
            rep.input_prompts,
            rep.deduplicated_prompts,
            rep.candidate_pass_rate * 100.0,
            rep.sft_examples,
            rep.eval_examples,
            rep.dpo_pairs,
            rep.grpo_prompts,
            args.out.display()
        );
    }
    Ok(())
}

/// Executes `tensa train eval-gate` (exits non-zero if the promotion gate fails).
#[allow(clippy::disallowed_methods)]
pub fn run_train_eval_gate(args: TrainEvalGateArgs) -> Result<()> {
    let cases = load_task_eval_cases_jsonl(&args.suite)?;
    let train_prompts: Option<HashSet<String>> = if let Some(ref tp) = args.train_prompts {
        let raw = fs::read_to_string(tp)
            .with_context(|| format!("failed to read train prompts `{}`", tp.display()))?;
        let mut set = HashSet::new();
        for line in raw.lines() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line)
                && let Some(p) = v.get("prompt").and_then(serde_json::Value::as_str)
            {
                set.insert(p.trim().to_ascii_lowercase());
            }
        }
        Some(set)
    } else {
        None
    };
    let cfg = TaskEvalGateConfig {
        default_verifier: args.verifier,
        min_pass_rate: args.min_pass_rate,
        max_regressions: args.max_regressions,
        ..TaskEvalGateConfig::default()
    };
    let rep = evaluate_task_gate(&cases, &cfg, train_prompts.as_ref())?;
    if let Some(ref out_path) = args.out {
        fs::write(out_path, serde_json::to_vec_pretty(&rep)?)?;
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&rep)?);
    } else {
        println!(
            "Eval Gate [{}]: base={:.1}% -> cand={:.1}% ({:+.1} pp) | improved={} regressed={} \
             leakage={}",
            if rep.gate_passed { "PASS" } else { "FAIL" },
            rep.base_pass_rate * 100.0,
            rep.candidate_pass_rate * 100.0,
            rep.delta_pp,
            rep.improved,
            rep.regressed,
            rep.leakage_count
        );
        for reason in &rep.gate_reasons {
            println!("  - {reason}");
        }
    }
    if !rep.gate_passed {
        bail!("task eval gate failed: {}", rep.gate_reasons.join("; "));
    }
    Ok(())
}

/// Executes `tensa train audio-flywheel`.
#[allow(clippy::disallowed_methods)]
pub fn run_train_audio_flywheel(args: TrainAudioFlywheelArgs) -> Result<()> {
    let raw = fs::read_to_string(&args.input)
        .with_context(|| format!("failed to read `{}`", args.input.display()))?;
    match args.mode.trim().to_ascii_lowercase().as_str() {
        "tts-to-asr" | "tts_to_asr" => {
            let mut cands = Vec::new();
            for (idx, line) in raw.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let row: SynthesizedAsrCandidate = serde_json::from_str(line)
                    .with_context(|| format!("line {} invalid SynthesizedAsrCandidate", idx + 1))?;
                cands.push(row);
            }
            let rep = build_asr_dataset_from_tts(
                &cands,
                &args.out,
                &TtsToAsrConfig {
                    min_mos: args.min_mos,
                    eval_fraction: args.eval_fraction,
                    ..TtsToAsrConfig::default()
                },
            )?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "TTS->ASR Flywheel: {} clips -> train={} eval={} rejected={} (mean MOS {:.2})",
                    rep.total_candidates,
                    rep.train_clips,
                    rep.eval_clips,
                    rep.rejected_quality,
                    rep.mean_kept_mos
                );
            }
            Ok(())
        }
        "tts-reward-mine" | "tts_reward_mine" => {
            let mut groups = Vec::new();
            for (idx, line) in raw.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let row: TtsRewardGroup = serde_json::from_str(line)
                    .with_context(|| format!("line {} invalid TtsRewardGroup", idx + 1))?;
                groups.push(row);
            }
            let rep =
                mine_tts_preference_dataset(&groups, &args.out, AudioRewardWeights::default())?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "TTS Reward Flywheel: {} groups -> SFT={} DPO={} (mean chosen reward {:.3})",
                    rep.total_groups, rep.sft_selected, rep.dpo_pairs, rep.mean_chosen_reward
                );
            }
            Ok(())
        }
        other => bail!("unknown --mode `{other}` (expected `tts-to-asr` or `tts-reward-mine`)"),
    }
}
