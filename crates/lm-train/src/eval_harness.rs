//! Deterministic task-level evaluation harness & regression gate (`clade:DES-556` §2,
//! `clade:PLAN-127` Phase 2).
//!
//! Complements NLL/perplexity evaluation in [`crate::eval`] with business-level deterministic
//! scoring (`exact`, `contains`, `regex:...`, `json`, `json-keys:...`, `json-schema:...`,
//! `numeric-tol:<eps>`, `wer:<max_wer>`), per-tag breakdowns, latency percentiles, train/eval
//! leakage detection, and automated pass/fail promotion gating.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::{LmTrainError, Result},
    reward::RewardVerifier,
};

const MAX_EVAL_CASES: usize = 50_000;
const MAX_EVAL_SUITE_BYTES: u64 = 64 * 1024 * 1024;

/// Single evaluated test case comparing a baseline output against a candidate output.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TaskEvalCase {
    /// Optional stable case identifier.
    #[serde(default)]
    pub id: String,
    /// Input prompt.
    pub prompt: String,
    /// Expected ground-truth reference string.
    #[serde(default)]
    pub expected: String,
    /// Output produced by the baseline (unmodified) model.
    #[serde(default)]
    pub base_output: String,
    /// Output produced by the candidate (fine-tuned / distilled / QAT) model.
    pub candidate_output: String,
    /// Optional per-case verifier spec overriding the suite default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<String>,
    /// Optional inline JSON Schema for strict structural checks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_schema: Option<Value>,
    /// Optional category tags (`"billing"`, `"code"`, `"zh-en"`, ...).
    #[serde(default)]
    pub tags: Vec<String>,
    /// Case importance weight (defaults to `1.0`).
    #[serde(default = "default_weight")]
    pub weight: f64,
    /// Optional baseline generation latency in milliseconds.
    #[serde(default)]
    pub base_latency_ms: u64,
    /// Optional candidate generation latency in milliseconds.
    #[serde(default)]
    pub candidate_latency_ms: u64,
}

const fn default_weight() -> f64 {
    1.0
}

/// Gate thresholds and default scoring rules for [`evaluate_task_gate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TaskEvalGateConfig {
    /// Default verifier spec when a case does not specify its own (`exact`, `contains`, `json`,
    /// `json-keys:...`, `regex:...`, `numeric-tol:<eps>`, `wer:<max_wer>`).
    #[serde(default = "default_eval_verifier")]
    pub default_verifier: String,
    /// Minimum score (`0.0..=1.0`) counted as a pass.
    #[serde(default = "default_pass_threshold")]
    pub pass_threshold: f64,
    /// Minimum weighted candidate pass rate required for the gate to pass (`0.0..=1.0`).
    #[serde(default = "default_min_pass_rate")]
    pub min_pass_rate: f64,
    /// Maximum allowed count of regressed cases (base passed, candidate failed).
    #[serde(default)]
    pub max_regressions: usize,
    /// Maximum allowed prompt overlap with training prompts (`0` = strict zero-leakage gate).
    #[serde(default)]
    pub max_leakage: usize,
    /// Timeout for external subprocess verifiers in milliseconds.
    #[serde(default = "default_timeout_ms")]
    pub verifier_timeout_ms: u64,
}

fn default_eval_verifier() -> String {
    "exact".to_owned()
}
const fn default_pass_threshold() -> f64 {
    0.5
}
const fn default_min_pass_rate() -> f64 {
    0.7
}
const fn default_timeout_ms() -> u64 {
    5_000
}

impl Default for TaskEvalGateConfig {
    fn default() -> Self {
        Self {
            default_verifier: default_eval_verifier(),
            pass_threshold: default_pass_threshold(),
            min_pass_rate: default_min_pass_rate(),
            max_regressions: 0,
            max_leakage: 0,
            verifier_timeout_ms: default_timeout_ms(),
        }
    }
}

/// Classification of one baseline-vs-candidate evaluation case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalCaseStatus {
    /// Baseline failed and candidate passed.
    Improved,
    /// Baseline passed and candidate failed (regression).
    Regressed,
    /// Both baseline and candidate passed.
    BothPass,
    /// Both baseline and candidate failed.
    BothFail,
}

/// Itemized evaluation result for one test case.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskEvalCaseDiff {
    /// Case index or explicit ID.
    pub id: String,
    /// Prompt text.
    pub prompt: String,
    /// Ground-truth expected string.
    pub expected: String,
    /// Baseline output.
    pub base_output: String,
    /// Candidate output.
    pub candidate_output: String,
    /// Baseline score (`0.0..=1.0`).
    pub base_score: f64,
    /// Candidate score (`0.0..=1.0`).
    pub candidate_score: f64,
    /// Outcome classification.
    pub status: EvalCaseStatus,
    /// Case tags.
    pub tags: Vec<String>,
}

/// Per-tag pass rate summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TagEvalSummary {
    /// Cases carrying this tag.
    pub count: usize,
    /// Baseline pass rate (`0.0..=1.0`).
    pub base_pass_rate: f64,
    /// Candidate pass rate (`0.0..=1.0`).
    pub candidate_pass_rate: f64,
    /// Candidate minus baseline in percentage points (`-100.0..=100.0`).
    pub delta_pp: f64,
}

/// Full regression & promotion gate report returned by [`evaluate_task_gate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskEvalGateReport {
    /// Total evaluated cases.
    pub total_cases: usize,
    /// Weighted baseline pass rate (`0.0..=1.0`).
    pub base_pass_rate: f64,
    /// Weighted candidate pass rate (`0.0..=1.0`).
    pub candidate_pass_rate: f64,
    /// Improvement in percentage points (`(candidate - base) * 100`).
    pub delta_pp: f64,
    /// Mean baseline verifier score.
    pub base_mean_score: f64,
    /// Mean candidate verifier score.
    pub candidate_mean_score: f64,
    /// Number of improved cases.
    pub improved: usize,
    /// Number of regressed cases.
    pub regressed: usize,
    /// Number of cases where both passed.
    pub both_pass: usize,
    /// Number of cases where both failed.
    pub both_fail: usize,
    /// Overlap count against optional training prompts.
    pub leakage_count: usize,
    /// Candidate P50 latency in milliseconds.
    pub p50_latency_ms: u64,
    /// Candidate P95 latency in milliseconds.
    pub p95_latency_ms: u64,
    /// Per-tag metrics.
    pub by_tag: BTreeMap<String, TagEvalSummary>,
    /// Final automated promotion gate decision.
    pub gate_passed: bool,
    /// Human-readable gate failure reasons (empty when `gate_passed == true`).
    pub gate_reasons: Vec<String>,
    /// Itemized case results (regressions & improvements ordered first).
    pub cases: Vec<TaskEvalCaseDiff>,
}

fn tokenize_wer_units(text: &str) -> Vec<String> {
    let mut units = Vec::new();
    let mut word = String::new();
    for ch in text.chars() {
        let is_cjk = matches!(
            ch as u32,
            0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3040..=0x30FF | 0xAC00..=0xD7AF
        );
        if is_cjk {
            if !word.is_empty() {
                units.push(std::mem::take(&mut word));
            }
            units.push(ch.to_string());
        } else if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                word.push(lc);
            }
        } else if !word.is_empty() {
            units.push(std::mem::take(&mut word));
        }
    }
    if !word.is_empty() {
        units.push(word);
    }
    units
}

/// Computes normalized Word/Character Error Rate (`0.0` = exact match, higher = worse) via
/// Levenshtein distance over word tokens (with character-level segmentation for CJK scripts).
#[must_use]
pub fn compute_wer(reference: &str, hypothesis: &str) -> f64 {
    let ref_words = tokenize_wer_units(reference);
    let hyp_words = tokenize_wer_units(hypothesis);
    if ref_words.is_empty() {
        return if hyp_words.is_empty() { 0.0 } else { 1.0 };
    }
    let m = ref_words.len();
    let n = hyp_words.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(ref_words[i - 1] != hyp_words[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    (prev[n] as f64) / (m as f64)
}

enum CompiledEvalVerifier {
    NumericTol(f64),
    Wer(f64),
    Reward(RewardVerifier),
}

impl CompiledEvalVerifier {
    fn compile(spec: &str, timeout_ms: u64) -> Result<Self> {
        let trimmed = spec.trim();
        if let Some(eps_str) = trimmed.strip_prefix("numeric-tol:") {
            let eps: f64 = eps_str.trim().parse().map_err(|_| {
                LmTrainError::InvalidInput(format!("invalid numeric-tol epsilon `{eps_str}`"))
            })?;
            if !eps.is_finite() || eps < 0.0 {
                return Err(LmTrainError::InvalidInput(format!(
                    "numeric-tol epsilon must be finite >= 0, got `{eps_str}`"
                )));
            }
            return Ok(Self::NumericTol(eps));
        }
        if let Some(max_wer_str) = trimmed.strip_prefix("wer:") {
            let max_wer: f64 = max_wer_str.trim().parse().map_err(|_| {
                LmTrainError::InvalidInput(format!("invalid wer threshold `{max_wer_str}`"))
            })?;
            if !max_wer.is_finite() || !(0.0..=1.0).contains(&max_wer) {
                return Err(LmTrainError::InvalidInput(format!(
                    "wer threshold must be finite in 0.0..=1.0, got `{max_wer_str}`"
                )));
            }
            return Ok(Self::Wer(max_wer));
        }
        Ok(Self::Reward(RewardVerifier::from_spec(
            trimmed, timeout_ms,
        )?))
    }

    fn score(&self, prompt: &str, output: &str, expected: &str) -> Result<f64> {
        match self {
            Self::NumericTol(eps) => {
                let exp_val = extract_last_number(expected);
                let got_val = extract_last_number(output);
                Ok(match (exp_val, got_val) {
                    (Some(a), Some(b)) if (a - b).abs() <= *eps => 1.0,
                    _ => 0.0,
                })
            }
            Self::Wer(max_wer) => {
                let wer = compute_wer(expected, output);
                if wer <= *max_wer {
                    Ok((1.0 - wer).clamp(0.0, 1.0))
                } else {
                    Ok(0.0)
                }
            }
            Self::Reward(v) => v.score(prompt, output, expected),
        }
    }
}

fn extract_last_number(s: &str) -> Option<f64> {
    s.split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<f64>().ok())
        .rfind(|v| v.is_finite())
}

fn percentile_u64(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Evaluates `cases` deterministically and renders a full [`TaskEvalGateReport`].
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on empty/oversized suite or invalid verifier spec.
pub fn evaluate_task_gate(
    cases: &[TaskEvalCase],
    cfg: &TaskEvalGateConfig,
    train_prompts: Option<&HashSet<String>>,
) -> Result<TaskEvalGateReport> {
    if cases.is_empty() || cases.len() > MAX_EVAL_CASES {
        return Err(LmTrainError::InvalidInput(format!(
            "eval suite must contain 1..={MAX_EVAL_CASES} cases"
        )));
    }
    if !(0.0..=1.0).contains(&cfg.pass_threshold) || !(0.0..=1.0).contains(&cfg.min_pass_rate) {
        return Err(LmTrainError::InvalidInput(
            "passThreshold and minPassRate must be in 0.0..=1.0".to_owned(),
        ));
    }

    let mut weight_sum = 0.0_f64;
    let mut base_pass_w = 0.0_f64;
    let mut cand_pass_w = 0.0_f64;
    let mut base_score_w = 0.0_f64;
    let mut cand_score_w = 0.0_f64;
    let mut improved = 0usize;
    let mut regressed = 0usize;
    let mut both_pass = 0usize;
    let mut both_fail = 0usize;
    let mut leakage_count = 0usize;
    let mut latencies: Vec<u64> = Vec::with_capacity(cases.len());
    let mut tag_accum: BTreeMap<String, (usize, f64, f64, f64)> = BTreeMap::new();
    let mut verifier_cache: HashMap<String, CompiledEvalVerifier> = HashMap::new();
    let mut diffs: Vec<TaskEvalCaseDiff> = Vec::with_capacity(cases.len());

    for (idx, c) in cases.iter().enumerate() {
        let w = if c.weight.is_finite() && c.weight > 0.0 {
            c.weight
        } else {
            1.0
        };
        if let Some(train_set) = train_prompts
            && train_set.contains(&c.prompt.trim().to_ascii_lowercase())
        {
            leakage_count += 1;
        }
        let (base_score, cand_score) = if let Some(ref schema) = c.inline_schema {
            let v = RewardVerifier::JsonSchema(schema.clone());
            (
                v.score(&c.prompt, &c.base_output, &c.expected)?
                    .clamp(0.0, 1.0),
                v.score(&c.prompt, &c.candidate_output, &c.expected)?
                    .clamp(0.0, 1.0),
            )
        } else {
            let spec = c
                .verifier
                .as_deref()
                .unwrap_or(cfg.default_verifier.as_str())
                .trim();
            if !verifier_cache.contains_key(spec) {
                verifier_cache.insert(
                    spec.to_owned(),
                    CompiledEvalVerifier::compile(spec, cfg.verifier_timeout_ms)?,
                );
            }
            let compiled = verifier_cache
                .get(spec)
                .ok_or_else(|| LmTrainError::InvalidInput("verifier cache miss".to_owned()))?;
            (
                compiled
                    .score(&c.prompt, &c.base_output, &c.expected)?
                    .clamp(0.0, 1.0),
                compiled
                    .score(&c.prompt, &c.candidate_output, &c.expected)?
                    .clamp(0.0, 1.0),
            )
        };

        let base_ok = base_score >= cfg.pass_threshold;
        let cand_ok = cand_score >= cfg.pass_threshold;
        let status = match (base_ok, cand_ok) {
            (false, true) => {
                improved += 1;
                EvalCaseStatus::Improved
            }
            (true, false) => {
                regressed += 1;
                EvalCaseStatus::Regressed
            }
            (true, true) => {
                both_pass += 1;
                EvalCaseStatus::BothPass
            }
            (false, false) => {
                both_fail += 1;
                EvalCaseStatus::BothFail
            }
        };

        weight_sum += w;
        if base_ok {
            base_pass_w += w;
        }
        if cand_ok {
            cand_pass_w += w;
        }
        base_score_w += base_score * w;
        cand_score_w += cand_score * w;
        if c.candidate_latency_ms > 0 {
            latencies.push(c.candidate_latency_ms);
        }

        for tag in &c.tags {
            let entry = tag_accum.entry(tag.clone()).or_insert((0, 0.0, 0.0, 0.0));
            entry.0 += 1;
            entry.1 += w;
            if base_ok {
                entry.2 += w;
            }
            if cand_ok {
                entry.3 += w;
            }
        }

        diffs.push(TaskEvalCaseDiff {
            id: if c.id.trim().is_empty() {
                format!("case-{}", idx + 1)
            } else {
                c.id.clone()
            },
            prompt: c.prompt.clone(),
            expected: c.expected.clone(),
            base_output: c.base_output.clone(),
            candidate_output: c.candidate_output.clone(),
            base_score,
            candidate_score: cand_score,
            status,
            tags: c.tags.clone(),
        });
    }

    // Order regressions first, then improvements, for rapid triage.
    diffs.sort_by_key(|d| match d.status {
        EvalCaseStatus::Regressed => 0u8,
        EvalCaseStatus::Improved => 1u8,
        EvalCaseStatus::BothFail => 2u8,
        EvalCaseStatus::BothPass => 3u8,
    });

    latencies.sort_unstable();
    let base_pass_rate = base_pass_w / weight_sum;
    let candidate_pass_rate = cand_pass_w / weight_sum;
    let delta_pp = (candidate_pass_rate - base_pass_rate) * 100.0;

    let mut by_tag = BTreeMap::new();
    for (tag, (cnt, w_tot, bp, cp)) in tag_accum {
        let denom = w_tot.max(1e-9);
        let br = bp / denom;
        let cr = cp / denom;
        by_tag.insert(
            tag,
            TagEvalSummary {
                count: cnt,
                base_pass_rate: br,
                candidate_pass_rate: cr,
                delta_pp: (cr - br) * 100.0,
            },
        );
    }

    let mut gate_reasons = Vec::new();
    if candidate_pass_rate < cfg.min_pass_rate {
        gate_reasons.push(format!(
            "candidate pass rate {:.1}% is below minimum gate {:.1}%",
            candidate_pass_rate * 100.0,
            cfg.min_pass_rate * 100.0
        ));
    }
    if regressed > cfg.max_regressions {
        gate_reasons.push(format!(
            "detected {regressed} regressions (max allowed: {})",
            cfg.max_regressions
        ));
    }
    if leakage_count > cfg.max_leakage {
        gate_reasons.push(format!(
            "detected {leakage_count} train/eval prompt overlaps (max allowed: {})",
            cfg.max_leakage
        ));
    }

    Ok(TaskEvalGateReport {
        total_cases: cases.len(),
        base_pass_rate,
        candidate_pass_rate,
        delta_pp,
        base_mean_score: base_score_w / weight_sum,
        candidate_mean_score: cand_score_w / weight_sum,
        improved,
        regressed,
        both_pass,
        both_fail,
        leakage_count,
        p50_latency_ms: percentile_u64(&latencies, 0.50),
        p95_latency_ms: percentile_u64(&latencies, 0.95),
        by_tag,
        gate_passed: gate_reasons.is_empty(),
        gate_reasons,
        cases: diffs,
    })
}

/// Loads [`TaskEvalCase`] rows from a JSONL file on disk.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on empty input or malformed JSON.
#[allow(clippy::disallowed_methods)]
pub fn load_task_eval_cases_jsonl(path: &Path) -> Result<Vec<TaskEvalCase>> {
    let meta = fs::metadata(path)?;
    if !meta.is_file() || meta.len() > MAX_EVAL_SUITE_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "eval suite `{}` must be a regular file <= {MAX_EVAL_SUITE_BYTES} bytes",
            path.display()
        )));
    }
    let raw = fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: TaskEvalCase = serde_json::from_str(trimmed).map_err(|e| {
            LmTrainError::InvalidInput(format!("line {} invalid TaskEvalCase: {e}", idx + 1))
        })?;
        out.push(row);
    }
    if out.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "no TaskEvalCase records found in `{}`",
            path.display()
        )));
    }
    Ok(out)
}

/// Summary returned by [`export_failed_cases_to_curriculum`] (`clade:DES-560` §4).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CurriculumExportReport {
    /// Total failed/regressed cases written to the curriculum JSONL.
    pub exported_cases: usize,
    /// Highest-priority regressed cases (base passed, candidate failed).
    pub regressed_cases: usize,
    /// Persistent hard failures (both base and candidate failed).
    pub hard_fail_cases: usize,
    /// Duplicate prompts skipped during deduplication.
    pub skipped_duplicates: usize,
    /// Destination curriculum JSONL file path.
    pub out_path: String,
}

/// Turns failing cases from a [`TaskEvalGateReport`] into a prioritized, deduplicated training
/// curriculum JSONL (`Regressed` first, then `BothFail`) so users close the evaluation-to-training
/// flywheel in one click (`clade:DES-560` §4, `clade:PLAN-131` Phase 3.1).
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on length mismatch or propagates filesystem I/O errors.
#[allow(clippy::disallowed_methods)]
pub fn export_failed_cases_to_curriculum(
    cases: &[TaskEvalCase],
    report: &TaskEvalGateReport,
    out_path: &Path,
    max_cases: usize,
) -> Result<CurriculumExportReport> {
    if cases.len() != report.cases.len() {
        return Err(LmTrainError::InvalidInput(format!(
            "cases len ({}) does not match report.cases len ({})",
            cases.len(),
            report.cases.len()
        )));
    }
    if out_path.is_dir() {
        return Err(LmTrainError::InvalidInput(format!(
            "curriculum output path `{}` is a directory",
            out_path.display()
        )));
    }
    let verifier_by_id: HashMap<String, Option<&str>> = cases
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let key = if c.id.trim().is_empty() {
                format!("case-{}", idx + 1)
            } else {
                c.id.clone()
            };
            (key, c.verifier.as_deref())
        })
        .collect();

    let mut ordered_diffs: Vec<(&TaskEvalCaseDiff, &'static str)> = Vec::new();
    for diff in &report.cases {
        if diff.status == EvalCaseStatus::Regressed {
            ordered_diffs.push((diff, "regressed"));
        }
    }
    for diff in &report.cases {
        if diff.status == EvalCaseStatus::BothFail {
            ordered_diffs.push((diff, "hard_fail"));
        }
    }

    let cap = if max_cases == 0 {
        usize::MAX
    } else {
        max_cases
    };
    let mut seen_prompts: HashSet<String> = HashSet::new();
    let mut lines: Vec<String> = Vec::new();
    let mut regressed_cases = 0_usize;
    let mut hard_fail_cases = 0_usize;
    let mut skipped_duplicates = 0_usize;

    for (diff, difficulty) in ordered_diffs {
        if lines.len() >= cap {
            break;
        }
        let norm_prompt = diff
            .prompt
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        if !seen_prompts.insert(norm_prompt) {
            skipped_duplicates += 1;
            continue;
        }
        let verifier = verifier_by_id.get(diff.id.as_str()).copied().flatten();
        let row = serde_json::json!({
            "id": diff.id,
            "prompt": diff.prompt,
            "completion": diff.expected,
            "expected": diff.expected,
            "difficulty": difficulty,
            "tags": diff.tags,
            "verifier": verifier,
        });
        let line = serde_json::to_string(&row)?;
        lines.push(line);
        if difficulty == "regressed" {
            regressed_cases += 1;
        } else {
            hard_fail_cases += 1;
        }
    }

    if lines.is_empty() {
        // Do not clobber an existing file when 0 failed/regressed cases were found.
        return Ok(CurriculumExportReport {
            exported_cases: 0,
            regressed_cases: 0,
            hard_fail_cases: 0,
            skipped_duplicates,
            out_path: out_path.display().to_string(),
        });
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    static CURRICULUM_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = CURRICULUM_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut tmp_os = out_path.as_os_str().to_os_string();
    tmp_os.push(format!(".tmp.{}.{seq}", std::process::id()));
    let tmp_path = PathBuf::from(tmp_os);
    let mut payload = lines.join("\n");
    payload.push('\n');
    if let Err(err) = fs::write(&tmp_path, payload) {
        let _ = fs::remove_file(&tmp_path);
        return Err(LmTrainError::Io(err));
    }
    if let Err(err) = fs::rename(&tmp_path, out_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(LmTrainError::Io(err));
    }

    Ok(CurriculumExportReport {
        exported_cases: lines.len(),
        regressed_cases,
        hard_fail_cases,
        skipped_duplicates,
        out_path: out_path.display().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_task_eval_gate_wer_numeric_json_and_regressions() {
        assert!((compute_wer("the quick brown fox", "the quick brown fox") - 0.0).abs() < 1e-9);
        assert!((compute_wer("one two three four", "one two five four") - 0.25).abs() < 1e-9);

        let cases = vec![
            TaskEvalCase {
                id: "json-1".to_owned(),
                prompt: "Classify billing".to_owned(),
                expected: String::new(),
                base_output: "probably billing".to_owned(),
                candidate_output: r#"{"category":"billing","priority":"high"}"#.to_owned(),
                verifier: Some("json-keys:category,priority".to_owned()),
                inline_schema: None,
                tags: vec!["json".to_owned()],
                weight: 1.0,
                base_latency_ms: 40,
                candidate_latency_ms: 35,
            },
            TaskEvalCase {
                id: "math-1".to_owned(),
                prompt: "Compute pi".to_owned(),
                expected: "3.1416".to_owned(),
                base_output: "3.1415".to_owned(),
                candidate_output: "3.1416".to_owned(),
                verifier: Some("numeric-tol:0.001".to_owned()),
                inline_schema: None,
                tags: vec!["math".to_owned()],
                weight: 1.0,
                base_latency_ms: 20,
                candidate_latency_ms: 18,
            },
            TaskEvalCase {
                id: "asr-1".to_owned(),
                prompt: "Transcribe audio".to_owned(),
                expected: "myocardial infarction protocol".to_owned(),
                base_output: "my card deal in fraction protocol".to_owned(),
                candidate_output: "myocardial infarction protocol".to_owned(),
                verifier: Some("wer:0.2".to_owned()),
                inline_schema: None,
                tags: vec!["asr".to_owned()],
                weight: 1.0,
                base_latency_ms: 90,
                candidate_latency_ms: 75,
            },
        ];

        let cfg = TaskEvalGateConfig {
            min_pass_rate: 0.9,
            max_regressions: 0,
            ..TaskEvalGateConfig::default()
        };
        let rep = evaluate_task_gate(&cases, &cfg, None).expect("eval gate succeeds");
        assert!(rep.gate_passed);
        assert_eq!(rep.improved, 2);
        assert_eq!(rep.both_pass, 1);
        assert_eq!(rep.regressed, 0);
        assert!((rep.candidate_pass_rate - 1.0).abs() < 1e-9);
        assert!(rep.delta_pp > 60.0);
        assert_eq!(rep.by_tag.len(), 3);
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_export_failed_cases_to_curriculum_prioritizes_regressions_and_dedups() {
        let cases = vec![
            TaskEvalCase {
                id: "fail-1".to_owned(),
                prompt: "Hard question A".to_owned(),
                expected: "42".to_owned(),
                base_output: "0".to_owned(),
                candidate_output: "1".to_owned(),
                verifier: Some("exact".to_owned()),
                inline_schema: None,
                tags: vec!["math".to_owned()],
                weight: 1.0,
                base_latency_ms: 10,
                candidate_latency_ms: 10,
            },
            TaskEvalCase {
                id: "reg-1".to_owned(),
                prompt: "Regressed question B".to_owned(),
                expected: "yes".to_owned(),
                base_output: "yes".to_owned(),
                candidate_output: "no".to_owned(),
                verifier: Some("exact".to_owned()),
                inline_schema: None,
                tags: vec!["qa".to_owned()],
                weight: 1.0,
                base_latency_ms: 10,
                candidate_latency_ms: 10,
            },
            TaskEvalCase {
                id: "dup-fail".to_owned(),
                prompt: "  hard   question a ".to_owned(),
                expected: "42".to_owned(),
                base_output: "0".to_owned(),
                candidate_output: "1".to_owned(),
                verifier: Some("exact".to_owned()),
                inline_schema: None,
                tags: vec!["math".to_owned()],
                weight: 1.0,
                base_latency_ms: 10,
                candidate_latency_ms: 10,
            },
        ];
        let rep = evaluate_task_gate(&cases, &TaskEvalGateConfig::default(), None).expect("eval");
        assert_eq!(rep.regressed, 1);
        assert_eq!(rep.both_fail, 2);

        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("curriculum.jsonl");
        let cur = export_failed_cases_to_curriculum(&cases, &rep, &out, 0).expect("export");
        assert_eq!(cur.exported_cases, 2);
        assert_eq!(cur.regressed_cases, 1);
        assert_eq!(cur.hard_fail_cases, 1);
        assert_eq!(cur.skipped_duplicates, 1);

        let raw = fs::read_to_string(&out).expect("read jsonl");
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 2);
        // First line must be the regressed case, second the hard_fail case.
        assert!(lines[0].contains("\"id\":\"reg-1\""));
        assert!(lines[0].contains("\"difficulty\":\"regressed\""));
        assert!(lines[1].contains("\"id\":\"fail-1\""));
        assert!(lines[1].contains("\"difficulty\":\"hard_fail\""));
    }
}
