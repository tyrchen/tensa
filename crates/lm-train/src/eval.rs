//! Quantitative offline evaluation & multi-adapter comparison suite (`tensa eval`).
//!
//! Loads the frozen base model ONCE and evaluates `base` alongside any number of PEFT LoRA
//! adapters on the exact same held-out test set:
//! - Exact teacher-forced `mean_nll` and `perplexity` via [`CausalLoraTrainer::forward_logprobs`].
//! - Optional greedy generation scored with any built-in or external [`RewardVerifier`] (`exact`,
//!   `contains`, `regex:...`, `json`, `json-keys:...`, `json-schema:...`, `exit-code:...`,
//!   `cmd:...`).
//! - Automatic **regression list** highlighting every test example where `base` passed (`>= 0.5`)
//!   and a candidate adapter regressed (`< 0.5`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use serde::{Deserialize, Serialize};
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};

use crate::{
    data::CausalExample,
    error::{LmTrainError, Result},
    infer::CausalLmInferenceEngine,
    lora::{CausalLoraConfig, CausalLoraTrainer, LoraTarget},
    model::CausalLmModel,
    reward::RewardVerifier,
    sampler::SamplingParams,
};

/// One candidate to evaluate in [`run_eval_suite`] (`adapter_dir = None` means frozen Base model).
#[derive(Debug, Clone)]
pub struct EvalCandidateSpec {
    /// Human-readable label (`"base"`, `"v1"`, `"q4-r16"`, ...).
    pub name: String,
    /// Optional PEFT adapter directory (`None` evaluates the base model unmodified).
    pub adapter_dir: Option<PathBuf>,
}

/// Per-example evaluation outcome for a single candidate.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalSampleOutcome {
    /// 0-based index into the evaluation dataset.
    pub index: usize,
    /// Decoded prompt prefix.
    pub prompt: String,
    /// Decoded ground-truth completion.
    pub expected: String,
    /// Model greedy output (empty when `--metric` / generation is disabled).
    pub output: String,
    /// Teacher-forced mean NLL on this example's supervised tokens.
    pub nll: f64,
    /// Task verifier score (`0.0..=1.0`, `None` if generation scoring disabled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// Whether `score >= 0.5`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub passed: Option<bool>,
    /// Generation wall-clock latency in milliseconds (`0` when NLL-only).
    pub latency_ms: u64,
}

/// Aggregate metrics for one candidate (`base` or a named PEFT adapter).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalCandidateSummary {
    /// Candidate name (`"base"` or adapter name).
    pub name: String,
    /// Number of examples evaluated.
    pub num_examples: usize,
    /// Token-weighted mean NLL across the evaluation set.
    pub mean_nll: f64,
    /// Perplexity (`exp(mean_nll)`).
    pub perplexity: f64,
    /// Mean task verifier score (`None` when NLL-only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_score: Option<f64>,
    /// Pass rate (`score >= 0.5`, `None` when NLL-only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pass_rate: Option<f64>,
    /// Average generated output length in characters.
    pub avg_output_chars: f64,
    /// Average generation latency in milliseconds.
    pub avg_latency_ms: f64,
    /// Per-example outcomes.
    pub samples: Vec<EvalSampleOutcome>,
}

/// One test case where the Base model succeeded (`>= 0.5`) and a candidate adapter regressed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalRegressionItem {
    /// 0-based example index.
    pub index: usize,
    /// Decoded prompt.
    pub prompt: String,
    /// Ground-truth expected completion.
    pub expected: String,
    /// Base model output.
    pub base_output: String,
    /// Candidate adapter output.
    pub candidate_output: String,
    /// Base score.
    pub base_score: f64,
    /// Candidate score.
    pub candidate_score: f64,
}

/// Raw single-pass choice parsed from a pairwise LLM judge response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum JudgeChoice {
    /// Response A was preferred.
    A,
    /// Response B was preferred.
    B,
    /// Both responses were rated equal.
    Tie,
}

/// De-biased pairwise outcome for a candidate adapter vs Base after judging BOTH presentation
/// orders (`(Base=A, Candidate=B)` and `(Candidate=A, Base=B)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JudgeVerdict {
    /// Candidate adapter beat Base.
    Win,
    /// Tie (including position-biased flips cancelled out to eliminate position bias).
    Tie,
    /// Base model beat candidate adapter.
    Loss,
}

/// Per-example position-swapped blind LLM-as-a-Judge outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JudgePairOutcome {
    /// 0-based test example index.
    pub index: usize,
    /// Prompt evaluated.
    pub prompt: String,
    /// Judge choice when `A = base`, `B = candidate`.
    pub forward_choice: JudgeChoice,
    /// Judge choice when `A = candidate`, `B = base` (position-swapped pass).
    pub swapped_choice: JudgeChoice,
    /// Final position-de-biased verdict for the candidate adapter vs Base.
    pub verdict: JudgeVerdict,
    /// `true` when both presentation orders agreed.
    pub position_consistent: bool,
    /// Brief judge rationale.
    pub rationale: String,
}

/// Aggregate LLM-as-a-Judge pairwise summary for one candidate adapter vs Base.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JudgeSummary {
    /// Judge model name used (e.g. `gpt-4o-mini` or local `qwen3-4b`).
    pub judge_model: String,
    /// Total examples judged.
    pub total: usize,
    /// Candidate wins.
    pub wins: usize,
    /// Ties (including position-inconsistent flips).
    pub ties: usize,
    /// Candidate losses.
    pub losses: usize,
    /// Strict win rate (`wins / total`).
    pub win_rate: f64,
    /// Fraction of pairs where `(A=Base, B=Cand)` and `(A=Cand, B=Base)` agreed.
    pub position_consistent_rate: f64,
    /// Per-example pairwise outcomes.
    pub outcomes: Vec<JudgePairOutcome>,
}

/// Builds a strict blind pairwise evaluation prompt for an LLM judge.
#[must_use]
pub fn build_judge_prompt(
    prompt: &str,
    expected: &str,
    response_a: &str,
    response_b: &str,
) -> String {
    let ref_block = if expected.trim().is_empty() {
        String::new()
    } else {
        format!("\n[Reference Answer]\n{expected}\n")
    };
    format!(
        "Compare Response A and Response B for the user prompt below. Judge accuracy, \
         completeness, instruction following, and conciseness. Do NOT favor position or \
         length.\nOutput ONLY a single JSON object: {{\"winner\": \"A\" | \"B\" | \"TIE\", \
         \"reason\": \"<one short sentence>\"}}\n\n[User Prompt]\n{prompt}{ref_block}\n[Response \
         A]\n{response_a}\n\n[Response B]\n{response_b}"
    )
}

/// Parses a pairwise judge response into `(JudgeChoice, rationale)`.
///
/// Accepts strict JSON (`{"winner":"A","reason":"..."}`), markdown-fenced JSON, or plain-text
/// markers (`[[A]]`, `Winner: B`, `TIE`). Unparsable responses degrade safely to `Tie`.
#[must_use]
pub fn parse_judge_response(raw: &str) -> (JudgeChoice, String) {
    let trimmed = raw.trim();
    if let (Some(l), Some(r)) = (trimmed.find('{'), trimmed.rfind('}'))
        && l < r
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&trimmed[l..=r])
        && let Some(w) = v
            .get("winner")
            .or_else(|| v.get("choice"))
            .or_else(|| v.get("verdict"))
            .and_then(serde_json::Value::as_str)
    {
        let reason = v
            .get("reason")
            .or_else(|| v.get("rationale"))
            .or_else(|| v.get("explanation"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let choice = match w.trim().to_ascii_uppercase().as_str() {
            "A" | "RESPONSE A" | "[[A]]" => JudgeChoice::A,
            "B" | "RESPONSE B" | "[[B]]" => JudgeChoice::B,
            _ => JudgeChoice::Tie,
        };
        return (choice, reason);
    }

    let upper = trimmed.to_ascii_uppercase();
    let winner_token_choice = upper.find("WINNER:").and_then(|pos| {
        let after = upper[pos + "WINNER:".len()..].trim_start();
        let after = after
            .strip_prefix("RESPONSE")
            .map_or(after, str::trim_start);
        let tok: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect();
        match tok.as_str() {
            "A" => Some(JudgeChoice::A),
            "B" => Some(JudgeChoice::B),
            "TIE" => Some(JudgeChoice::Tie),
            _ => None,
        }
    });
    let choice = if upper.contains("[[A]]") || upper == "A" {
        JudgeChoice::A
    } else if upper.contains("[[B]]") || upper == "B" {
        JudgeChoice::B
    } else if let Some(c) = winner_token_choice {
        c
    } else {
        JudgeChoice::Tie
    };
    let short_reason: String = trimmed
        .replace(['\n', '\r'], " ")
        .chars()
        .take(160)
        .collect();
    (choice, short_reason)
}

/// Combines `(A=Base, B=Candidate)` and `(A=Candidate, B=Base)` judge choices into a single
/// position-de-biased `(JudgeVerdict, position_consistent)`.
///
/// - Candidate wins both passes (`B` then `A`) -> `(Win, true)`
/// - Candidate wins one pass and ties the other -> `(Win, false)`
/// - Base wins both passes (`A` then `B`) -> `(Loss, true)`
/// - Base wins one pass and ties the other -> `(Loss, false)`
/// - Both passes tie (`Tie` + `Tie`) -> `(Tie, true)`
/// - Contradictory passes (`A` + `A` or `B` + `B`, pure position bias) -> `(Tie, false)`
#[must_use]
pub const fn aggregate_judge_verdict(
    forward_choice: JudgeChoice,
    swapped_choice: JudgeChoice,
) -> (JudgeVerdict, bool) {
    let forward_score: i8 = match forward_choice {
        JudgeChoice::B => 1,
        JudgeChoice::Tie => 0,
        JudgeChoice::A => -1,
    };
    let swapped_score: i8 = match swapped_choice {
        JudgeChoice::A => 1,
        JudgeChoice::Tie => 0,
        JudgeChoice::B => -1,
    };
    let consistent = forward_score == swapped_score;
    let sum = forward_score + swapped_score;
    let verdict = if sum > 0 {
        JudgeVerdict::Win
    } else if sum < 0 {
        JudgeVerdict::Loss
    } else {
        JudgeVerdict::Tie
    };
    (verdict, consistent)
}

/// Aggregates per-example pairwise [`JudgePairOutcome`]s into a [`JudgeSummary`].
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn summarize_judge_outcomes(
    judge_model: String,
    outcomes: Vec<JudgePairOutcome>,
) -> JudgeSummary {
    let total = outcomes.len();
    let wins = outcomes
        .iter()
        .filter(|o| o.verdict == JudgeVerdict::Win)
        .count();
    let ties = outcomes
        .iter()
        .filter(|o| o.verdict == JudgeVerdict::Tie)
        .count();
    let losses = outcomes
        .iter()
        .filter(|o| o.verdict == JudgeVerdict::Loss)
        .count();
    let consistent = outcomes.iter().filter(|o| o.position_consistent).count();
    let denom = total.max(1) as f64;
    JudgeSummary {
        judge_model,
        total,
        wins,
        ties,
        losses,
        win_rate: wins as f64 / denom,
        position_consistent_rate: consistent as f64 / denom,
        outcomes,
    }
}

/// Complete multi-candidate evaluation report returned by [`run_eval_suite`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalSuiteReport {
    /// Model architecture type string.
    pub model_type: String,
    /// Active task verifier metric spec (if any).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metric: Option<String>,
    /// Number of test examples evaluated.
    pub num_examples: usize,
    /// Summary per candidate (`base` first, followed by each adapter).
    pub candidates: Vec<EvalCandidateSummary>,
    /// Per-adapter regressions relative to `base`.
    pub regressions: BTreeMap<String, Vec<EvalRegressionItem>>,
    /// Optional per-adapter position-swapped LLM-as-a-Judge summaries vs `base`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub judge_summaries: BTreeMap<String, JudgeSummary>,
}

impl EvalSuiteReport {
    /// Formats a clean side-by-side comparison table for terminal display.
    #[must_use]
    pub fn format_table(&self) -> String {
        let mut s = String::new();
        let metric_lbl = self.metric.as_deref().unwrap_or("nll-only");
        let _ = writeln!(
            s,
            "tensa eval | model={} | examples={} | metric={metric_lbl}",
            self.model_type, self.num_examples
        );
        let _ = writeln!(
            s,
            "  {:<18} {:>9} {:>9} {:>8} {:>8} {:>9} {:>12}",
            "CANDIDATE", "MEAN_NLL", "PPL", "SCORE", "PASS%", "AVG_MS", "REGRESSIONS"
        );
        for c in &self.candidates {
            let score_s = c
                .mean_score
                .map_or_else(|| "—".to_owned(), |v| format!("{v:.3}"));
            let pass_s = c
                .pass_rate
                .map_or_else(|| "—".to_owned(), |v| format!("{:.1}%", v * 100.0));
            let reg_s = if c.name == "base" {
                "—".to_owned()
            } else {
                self.regressions
                    .get(&c.name)
                    .map_or(0, Vec::len)
                    .to_string()
            };
            let _ = writeln!(
                s,
                "  {:<18} {:>9.4} {:>9.2} {:>8} {:>8} {:>8.1} {:>12}",
                c.name, c.mean_nll, c.perplexity, score_s, pass_s, c.avg_latency_ms, reg_s
            );
        }
        if !self.judge_summaries.is_empty() {
            let _ = writeln!(
                s,
                "\n  LLM-as-a-Judge (position-swapped blind A/B vs base):"
            );
            let _ = writeln!(
                s,
                "  {:<18} {:>8} {:>11} {:>12}  JUDGE",
                "CANDIDATE", "WIN%", "W / T / L", "CONSISTENT%"
            );
            for (name, j) in &self.judge_summaries {
                let wtl = format!("{} / {} / {}", j.wins, j.ties, j.losses);
                let _ = writeln!(
                    s,
                    "  {:<18} {:>7.1}% {:>11} {:>11.1}%  {}",
                    name,
                    j.win_rate * 100.0,
                    wtl,
                    j.position_consistent_rate * 100.0,
                    j.judge_model
                );
            }
        }
        s
    }

    /// Exports every failed, regressed, or LLM-as-a-Judge-lost example into a deduplicated,
    /// SFT-ready JSONL file at `out_path` (`{"prompt","completion","candidate","modelOutput",
    /// "reason"}`) to power the error-driven fine-tuning flywheel (`tensa eval --export-failures`
    /// -> `tensa data synth --seed-examples` / `tensa train auto --init-adapter`).
    ///
    /// Returns the number of unique failure rows written.
    ///
    /// # Errors
    ///
    /// Propagates filesystem write errors.
    #[allow(clippy::disallowed_methods)]
    pub fn export_failures_jsonl(&self, out_path: &Path) -> Result<usize> {
        let mut seen: std::collections::HashSet<(String, usize)> = std::collections::HashSet::new();
        let mut lines = String::new();
        let mut written = 0_usize;

        let mut push_row = |cand: &str,
                            idx: usize,
                            prompt: &str,
                            expected: &str,
                            model_output: &str,
                            reason: &str| {
            if prompt.trim().is_empty() || expected.trim().is_empty() {
                return;
            }
            if !seen.insert((cand.to_owned(), idx)) {
                return;
            }
            let row = serde_json::json!({
                "prompt": prompt,
                "completion": expected,
                "candidate": cand,
                "modelOutput": model_output,
                "reason": reason,
            });
            if let Ok(s) = serde_json::to_string(&row) {
                lines.push_str(&s);
                lines.push('\n');
                written += 1;
            }
        };

        // 1. Regressions vs Base (highest priority)
        for (cand, regs) in &self.regressions {
            for r in regs {
                push_row(
                    cand,
                    r.index,
                    &r.prompt,
                    &r.expected,
                    &r.candidate_output,
                    "regression_vs_base",
                );
            }
        }

        // 2. Any adapter sample that failed the metric verifier (`passed == Some(false)`)
        let has_adapters = self.candidates.iter().any(|c| c.name != "base");
        for cand in &self.candidates {
            if has_adapters && cand.name == "base" {
                continue;
            }
            for s in &cand.samples {
                if s.passed == Some(false) {
                    push_row(
                        &cand.name,
                        s.index,
                        &s.prompt,
                        &s.expected,
                        &s.output,
                        "metric_failed",
                    );
                }
            }
        }

        // 3. Any pair that lost under position-swapped LLM-as-a-Judge
        for (cand_name, summary) in &self.judge_summaries {
            let sample_map: BTreeMap<usize, &EvalSampleOutcome> = self
                .candidates
                .iter()
                .find(|c| c.name == *cand_name)
                .map(|c| c.samples.iter().map(|s| (s.index, s)).collect())
                .unwrap_or_default();
            for o in &summary.outcomes {
                if o.verdict == JudgeVerdict::Loss
                    && let Some(sample) = sample_map.get(&o.index)
                {
                    push_row(
                        cand_name,
                        o.index,
                        &sample.prompt,
                        &sample.expected,
                        &sample.output,
                        "judge_loss",
                    );
                }
            }
        }

        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp = out_path.with_extension("failures.tmp");
        fs::write(&tmp, lines)?;
        fs::rename(&tmp, out_path)?;
        Ok(written)
    }
}

#[allow(clippy::disallowed_methods)]
fn read_peft_rank_alpha(adapter_dir: &Path) -> Result<(usize, f32)> {
    let raw = fs::read_to_string(adapter_dir.join("adapter_config.json"))?;
    let val: serde_json::Value = serde_json::from_str(&raw)?;
    let rank = usize::try_from(
        val.get("r")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                LmTrainError::InvalidInput("adapter_config.json missing `r`".to_owned())
            })?,
    )
    .map_err(|_| LmTrainError::InvalidInput("adapter_config.json `r` overflow".to_owned()))?;
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let alpha = val
        .get("lora_alpha")
        .and_then(serde_json::Value::as_f64)
        .map_or((rank * 2) as f32, |v| v as f32);
    Ok((rank, alpha))
}

fn split_prompt_expected(ex: &CausalExample) -> (Vec<u32>, Vec<u32>) {
    let Some(first_sup) = ex.targets.iter().position(|&t| t != CCE_IGNORE_INDEX) else {
        return (ex.input_ids.clone(), Vec::new());
    };
    let prompt_end = (first_sup + 1).min(ex.input_ids.len());
    let prompt_ids = ex.input_ids[..prompt_end].to_vec();
    let expected_ids: Vec<u32> = ex.targets[first_sup..]
        .iter()
        .copied()
        .filter(|&t| t != CCE_IGNORE_INDEX)
        .collect();
    (prompt_ids, expected_ids)
}

/// Evaluates `base` plus every PEFT adapter in `candidates` on `examples`, computing exact
/// teacher-forced NLL/perplexity and (when `metric_spec` is `Some` or `generate_outputs` is
/// `true`) greedy generation scores and regressions against `base`.
///
/// # Errors
///
/// Returns [`LmTrainError`] on empty examples, invalid metric specs, missing adapter files, or
/// GPU runtime errors.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub fn run_eval_suite<B: TrainBackend>(
    model: Arc<CausalLmModel<B>>,
    examples: &[CausalExample],
    adapters: &[EvalCandidateSpec],
    metric_spec: Option<&str>,
    generate_outputs: bool,
    max_new_tokens: usize,
    reward_timeout_ms: u64,
    seed: u64,
) -> Result<EvalSuiteReport> {
    run_eval_suite_with_baseline(
        model,
        examples,
        adapters,
        metric_spec,
        generate_outputs,
        max_new_tokens,
        reward_timeout_ms,
        seed,
        None,
    )
}

/// Evaluates `base` (or reuses a precomputed `baseline_base` summary from an earlier
/// `EvalSuiteReport` to avoid re-generating base outputs on every iteration) plus every PEFT
/// adapter in `adapters`.
///
/// # Errors
///
/// Returns [`LmTrainError`] on empty examples, mismatched baseline length, invalid metric specs,
/// missing adapter files, or GPU runtime errors.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub fn run_eval_suite_with_baseline<B: TrainBackend>(
    model: Arc<CausalLmModel<B>>,
    examples: &[CausalExample],
    adapters: &[EvalCandidateSpec],
    metric_spec: Option<&str>,
    generate_outputs: bool,
    max_new_tokens: usize,
    reward_timeout_ms: u64,
    seed: u64,
    baseline_base: Option<EvalCandidateSummary>,
) -> Result<EvalSuiteReport> {
    if examples.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "eval suite requires at least 1 test example".to_owned(),
        ));
    }
    if let Some(ref base) = baseline_base
        && (base.num_examples != examples.len() || base.samples.len() != examples.len())
    {
        return Err(LmTrainError::InvalidInput(format!(
            "baseline report `base` has {} examples, expected {} to match current eval dataset",
            base.num_examples,
            examples.len()
        )));
    }
    let verifier = match metric_spec {
        Some(spec) if !spec.trim().is_empty() => {
            Some(RewardVerifier::from_spec(spec, reward_timeout_ms)?)
        }
        _ => None,
    };
    let do_generate = generate_outputs || verifier.is_some();

    // Always include "base" as candidate 0 unless reused from `baseline_base` or supplied
    // explicitly.
    let mut summaries = Vec::with_capacity(adapters.len() + 1);
    let mut specs = Vec::with_capacity(adapters.len() + 1);
    if let Some(mut reused_base) = baseline_base {
        reused_base.name = "base".to_owned();
        summaries.push(reused_base);
    } else if !adapters.iter().any(|c| c.adapter_dir.is_none()) {
        specs.push(EvalCandidateSpec {
            name: "base".to_owned(),
            adapter_dir: None,
        });
    }
    specs.extend(adapters.iter().cloned());

    // Pre-decode prompts & expected answers once.
    let decoded_pairs: Vec<(Vec<u32>, String, String)> = examples
        .iter()
        .map(|ex| {
            let (p_ids, e_ids) = split_prompt_expected(ex);
            let p_txt = model.tokenizer().decode(&p_ids, true).unwrap_or_default();
            let e_txt = model.tokenizer().decode(&e_ids, true).unwrap_or_default();
            (p_ids, p_txt, e_txt)
        })
        .collect();

    // Build shared inference engine once if generation is requested, registering all adapters.
    let mut infer_engine = if do_generate {
        let max_prompt = decoded_pairs
            .iter()
            .map(|(p, _, _)| p.len())
            .max()
            .unwrap_or(64);
        let cap = (max_prompt + max_new_tokens.max(16) + 16).max(256);
        let mut eng = CausalLmInferenceEngine::new(Arc::clone(&model), cap)?;
        for spec in &specs {
            if let Some(ref dir) = spec.adapter_dir {
                eng.register_adapter(&spec.name, dir)?;
            }
        }
        Some(eng)
    } else {
        None
    };

    let gen_params = SamplingParams {
        max_new_tokens: max_new_tokens.max(1),
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: model.config().eos_token_ids.clone(),
    };

    for spec in &specs {
        let (rank, alpha, apply_lora) = match &spec.adapter_dir {
            Some(dir) => {
                let (r, a) = read_peft_rank_alpha(dir)?;
                (r, a, true)
            }
            None => (1, 1.0, false),
        };
        let mut trainer = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank,
                alpha,
                targets: LoraTarget::all(),
                seed,
                ..CausalLoraConfig::default()
            },
        )?;
        if let Some(ref dir) = spec.adapter_dir {
            trainer.load_peft(dir)?;
        }

        let mut total_nll_weighted = 0.0_f64;
        let mut total_sup_tokens = 0_usize;
        let mut score_sum = 0.0_f64;
        let mut pass_count = 0_usize;
        let mut total_chars = 0_usize;
        let mut total_latency_ms = 0_u64;
        let mut samples = Vec::with_capacity(examples.len());

        for (idx, ex) in examples.iter().enumerate() {
            let fwd = trainer.forward_logprobs(ex, apply_lora)?;
            if fwd.supervised_tokens > 0 {
                total_nll_weighted += fwd.mean_nll * (fwd.supervised_tokens as f64);
                total_sup_tokens += fwd.supervised_tokens;
            }

            let (ref p_ids, ref p_txt, ref e_txt) = decoded_pairs[idx];
            let (output, latency_ms) = if let Some(ref mut eng) = infer_engine {
                let t0 = Instant::now();
                let mut text = String::new();
                let adapter_name = spec.adapter_dir.as_ref().map(|_| spec.name.as_str());
                let _ = eng.generate_stream(
                    p_ids,
                    &gen_params,
                    adapter_name,
                    None,
                    seed.wrapping_add(idx as u64),
                    |_, delta| {
                        text.push_str(delta);
                        true
                    },
                )?;
                let ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
                (text.trim().to_owned(), ms)
            } else {
                (String::new(), 0)
            };

            total_chars = total_chars.saturating_add(output.chars().count());
            total_latency_ms = total_latency_ms.saturating_add(latency_ms);

            let (score, passed) = if let Some(ref v) = verifier {
                let sc = v.score(p_txt, &output, e_txt)?;
                let ok = sc >= 0.5;
                score_sum += sc;
                if ok {
                    pass_count += 1;
                }
                (Some(sc), Some(ok))
            } else {
                (None, None)
            };

            samples.push(EvalSampleOutcome {
                index: idx,
                prompt: p_txt.clone(),
                expected: e_txt.clone(),
                output,
                nll: fwd.mean_nll,
                score,
                passed,
                latency_ms,
            });
        }

        let mean_nll = if total_sup_tokens > 0 {
            total_nll_weighted / (total_sup_tokens as f64)
        } else {
            0.0
        };
        let n = examples.len().max(1) as f64;
        summaries.push(EvalCandidateSummary {
            name: spec.name.clone(),
            num_examples: examples.len(),
            mean_nll,
            perplexity: mean_nll.exp(),
            mean_score: verifier.as_ref().map(|_| score_sum / n),
            pass_rate: verifier.as_ref().map(|_| pass_count as f64 / n),
            avg_output_chars: total_chars as f64 / n,
            avg_latency_ms: total_latency_ms as f64 / n,
            samples,
        });
    }

    // Compute per-adapter regressions vs `base` whenever task scoring was enabled.
    let mut regressions: BTreeMap<String, Vec<EvalRegressionItem>> = BTreeMap::new();
    if verifier.is_some()
        && let Some(base) = summaries.iter().find(|c| c.name == "base")
    {
        for cand in &summaries {
            if cand.name == "base" {
                continue;
            }
            let mut reg = Vec::new();
            for (b, c) in base.samples.iter().zip(&cand.samples) {
                if b.passed == Some(true) && c.passed == Some(false) {
                    reg.push(EvalRegressionItem {
                        index: b.index,
                        prompt: b.prompt.clone(),
                        expected: b.expected.clone(),
                        base_output: b.output.clone(),
                        candidate_output: c.output.clone(),
                        base_score: b.score.unwrap_or(0.0),
                        candidate_score: c.score.unwrap_or(0.0),
                    });
                }
            }
            regressions.insert(cand.name.clone(), reg);
        }
    }

    Ok(EvalSuiteReport {
        model_type: model.config().model_type.clone(),
        metric: metric_spec.map(str::to_owned),
        num_examples: examples.len(),
        candidates: summaries,
        regressions,
        judge_summaries: BTreeMap::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_format_eval_comparison_table_cleanly() {
        let rep = EvalSuiteReport {
            model_type: "qwen3".to_owned(),
            metric: Some("json-keys:category".to_owned()),
            num_examples: 20,
            candidates: vec![
                EvalCandidateSummary {
                    name: "base".to_owned(),
                    num_examples: 20,
                    mean_nll: 2.1,
                    perplexity: 2.1_f64.exp(),
                    mean_score: Some(0.35),
                    pass_rate: Some(0.35),
                    avg_output_chars: 40.0,
                    avg_latency_ms: 12.5,
                    samples: Vec::new(),
                },
                EvalCandidateSummary {
                    name: "v1".to_owned(),
                    num_examples: 20,
                    mean_nll: 0.72,
                    perplexity: 0.72_f64.exp(),
                    mean_score: Some(0.95),
                    pass_rate: Some(0.95),
                    avg_output_chars: 32.0,
                    avg_latency_ms: 13.1,
                    samples: Vec::new(),
                },
            ],
            regressions: BTreeMap::from([("v1".to_owned(), Vec::new())]),
            judge_summaries: BTreeMap::from([(
                "v1".to_owned(),
                JudgeSummary {
                    judge_model: "gpt-4o-mini".to_owned(),
                    total: 20,
                    wins: 16,
                    ties: 3,
                    losses: 1,
                    win_rate: 0.8,
                    position_consistent_rate: 0.9,
                    outcomes: Vec::new(),
                },
            )]),
        };
        let table = rep.format_table();
        assert!(table.contains("base"));
        assert!(table.contains("v1"));
        assert!(table.contains("95.0%"));
        assert!(table.contains("LLM-as-a-Judge"));
        assert!(table.contains("80.0%"));
    }

    #[test]
    fn test_should_cancel_position_bias_and_parse_judge_responses() {
        // Consistent candidate win (B in forward pass, A in swapped pass).
        assert_eq!(
            aggregate_judge_verdict(JudgeChoice::B, JudgeChoice::A),
            (JudgeVerdict::Win, true)
        );
        // Consistent base win (A in forward pass, B in swapped pass).
        assert_eq!(
            aggregate_judge_verdict(JudgeChoice::A, JudgeChoice::B),
            (JudgeVerdict::Loss, true)
        );
        // Consistent tie.
        assert_eq!(
            aggregate_judge_verdict(JudgeChoice::Tie, JudgeChoice::Tie),
            (JudgeVerdict::Tie, true)
        );
        // Pure position bias (always picks A or always picks B) -> cancelled to Tie!
        assert_eq!(
            aggregate_judge_verdict(JudgeChoice::A, JudgeChoice::A),
            (JudgeVerdict::Tie, false)
        );
        assert_eq!(
            aggregate_judge_verdict(JudgeChoice::B, JudgeChoice::B),
            (JudgeVerdict::Tie, false)
        );
        // One win + one tie -> Win (not fully consistent).
        assert_eq!(
            aggregate_judge_verdict(JudgeChoice::B, JudgeChoice::Tie),
            (JudgeVerdict::Win, false)
        );
        assert_eq!(
            aggregate_judge_verdict(JudgeChoice::Tie, JudgeChoice::B),
            (JudgeVerdict::Loss, false)
        );

        let (ch, why) =
            parse_judge_response("```json\n{\"winner\":\"B\",\"reason\":\"More accurate\"}\n```");
        assert_eq!(ch, JudgeChoice::B);
        assert_eq!(why, "More accurate");

        let (ch2, _) = parse_judge_response("Winner: A because it followed JSON schema.");
        assert_eq!(ch2, JudgeChoice::A);

        let summary = summarize_judge_outcomes(
            "judge-test".to_owned(),
            vec![
                JudgePairOutcome {
                    index: 0,
                    prompt: "p1".to_owned(),
                    forward_choice: JudgeChoice::B,
                    swapped_choice: JudgeChoice::A,
                    verdict: JudgeVerdict::Win,
                    position_consistent: true,
                    rationale: "better".to_owned(),
                },
                JudgePairOutcome {
                    index: 1,
                    prompt: "p2".to_owned(),
                    forward_choice: JudgeChoice::A,
                    swapped_choice: JudgeChoice::A,
                    verdict: JudgeVerdict::Tie,
                    position_consistent: false,
                    rationale: "biased".to_owned(),
                },
            ],
        );
        assert_eq!(summary.wins, 1);
        assert_eq!(summary.ties, 1);
        assert_eq!(summary.losses, 0);
        assert!((summary.win_rate - 0.5).abs() < 1e-6);
        assert!((summary.position_consistent_rate - 0.5).abs() < 1e-6);
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_should_export_deduplicated_eval_failures_jsonl() {
        let rep = EvalSuiteReport {
            model_type: "qwen3".to_owned(),
            metric: Some("exact".to_owned()),
            num_examples: 2,
            candidates: vec![EvalCandidateSummary {
                name: "v1".to_owned(),
                num_examples: 2,
                mean_nll: 1.0,
                perplexity: 1.0_f64.exp(),
                mean_score: Some(0.5),
                pass_rate: Some(0.5),
                avg_output_chars: 5.0,
                avg_latency_ms: 5.0,
                samples: vec![
                    EvalSampleOutcome {
                        index: 0,
                        prompt: "Q1".to_owned(),
                        expected: "A1".to_owned(),
                        output: "WRONG".to_owned(),
                        nll: 1.5,
                        score: Some(0.0),
                        passed: Some(false),
                        latency_ms: 5,
                    },
                    EvalSampleOutcome {
                        index: 1,
                        prompt: "Q2".to_owned(),
                        expected: "A2".to_owned(),
                        output: "A2".to_owned(),
                        nll: 0.5,
                        score: Some(1.0),
                        passed: Some(true),
                        latency_ms: 5,
                    },
                ],
            }],
            regressions: BTreeMap::from([(
                "v1".to_owned(),
                vec![EvalRegressionItem {
                    index: 0,
                    prompt: "Q1".to_owned(),
                    expected: "A1".to_owned(),
                    base_output: "A1".to_owned(),
                    candidate_output: "WRONG".to_owned(),
                    base_score: 1.0,
                    candidate_score: 0.0,
                }],
            )]),
            judge_summaries: BTreeMap::new(),
        };
        let dir = tempfile::tempdir().unwrap();
        let out_file = dir.path().join("failures.jsonl");
        let n = rep.export_failures_jsonl(&out_file).unwrap();
        // Index 0 appears in both regressions and failed metric -> deduplicated to 1 row.
        assert_eq!(n, 1);
        let text = fs::read_to_string(&out_file).unwrap();
        assert!(text.contains("\"prompt\":\"Q1\""));
        assert!(text.contains("\"completion\":\"A1\""));
        assert!(text.contains("regression_vs_base"));
    }
}
