//! Pre-training dataset diagnostics and cleaning (`tensa data inspect`).
//!
//! Measures true untruncated token length distributions (`p50/p90/p95/p99/max`), exact truncation
//! rates at a target `--max-seq-len`, examples whose supervised assistant tokens would be wiped
//! out by truncation, exact duplicates, supervised-to-total token ratio, and actionable warnings
//! before burning GPU cycles.
#![forbid(unsafe_code)]

use std::{collections::HashSet, fmt::Write as _, fs, path::Path};

use serde::{Deserialize, Serialize};
use tensa_ops::CCE_IGNORE_INDEX;
use tokenizers::Tokenizer;

use crate::{
    config::CausalLmConfig,
    data::{
        CausalExample, DetectedDatasetKind, detect_dataset_kind, extract_raw_sft_json_rows,
        load_sft_dataset, preview_dataset_samples, tokenize_raw_json_value,
    },
    error::{LmTrainError, Result},
    template::ChatTemplate,
};

/// Train/eval prompt overlap and data leakage summary produced by [`check_train_eval_leakage`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LeakageReport {
    /// Total held-out evaluation examples audited.
    pub eval_examples: usize,
    /// Eval examples whose exact prompt token prefix appears in the training set.
    pub exact_prompt_overlaps: usize,
    /// Eval examples whose normalized (lowercased, whitespace-collapsed) prompt text appears in
    /// the training set.
    pub normalized_prompt_overlaps: usize,
    /// Fraction of evaluation examples overlapping with the training set (`0.0..=1.0`, union of
    /// exact token-prefix and normalized-text matches).
    pub overlap_ratio: f64,
    /// Up to 5 short snippets of leaked evaluation prompts.
    pub sample_leaked_prompts: Vec<String>,
    /// Mean total token length across training examples.
    #[serde(default)]
    pub train_mean_tokens: f64,
    /// Mean total token length across held-out evaluation examples.
    #[serde(default)]
    pub eval_mean_tokens: f64,
    /// Relative percentage shift between train and eval mean token lengths (`0.0..`).
    #[serde(default)]
    pub length_shift_pct: f64,
}

/// Complete pre-training diagnostic report returned by [`inspect_sft_dataset`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetInspectionReport {
    /// Detected dataset kind (`sft`, `dpo`, `grpo`, `asr`, `text_corpus`).
    pub detected_kind: DetectedDatasetKind,
    /// Target `max_seq_len` audited against.
    pub target_max_seq_len: usize,
    /// Total valid tokenized examples before truncation.
    pub valid_examples: usize,
    /// Number of examples exceeding `target_max_seq_len` (would be truncated).
    pub truncated_examples: usize,
    /// Fraction of examples exceeding `target_max_seq_len` (`0.0..=1.0`).
    pub truncated_ratio: f64,
    /// Examples that would lose ALL supervised assistant tokens if truncated to
    /// `target_max_seq_len`.
    pub wiped_supervised_on_truncate: usize,
    /// Exact duplicate tokenized examples (identical `input_ids` + `targets`).
    pub duplicate_examples: usize,
    /// Total tokens across all examples (untruncated).
    pub total_tokens: usize,
    /// Total supervised (non-masked) tokens across all examples.
    pub total_supervised_tokens: usize,
    /// Ratio of supervised tokens to total tokens (`0.0..=1.0`).
    pub supervised_ratio: f64,
    /// Minimum sequence length.
    pub min_len: usize,
    /// Median (`p50`) sequence length.
    pub p50_len: usize,
    /// `p90` sequence length.
    pub p90_len: usize,
    /// `p95` sequence length.
    pub p95_len: usize,
    /// `p99` sequence length.
    pub p99_len: usize,
    /// Maximum sequence length observed.
    pub max_len: usize,
    /// Recommended `--max-seq-len` (power-of-two / clean ceiling covering `p95`).
    pub recommended_max_seq_len: usize,
    /// Length distribution buckets `(label, count)`.
    pub length_histogram: Vec<(String, usize)>,
    /// Optional train/eval leakage audit when `--eval-data` was supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leakage: Option<LeakageReport>,
    /// Actionable diagnostics and warnings.
    pub warnings: Vec<String>,
}

impl DatasetInspectionReport {
    /// Attaches a [`LeakageReport`] and emits a prominent warning if any overlap was detected.
    pub fn attach_leakage(&mut self, leakage: LeakageReport) {
        if leakage.exact_prompt_overlaps > 0 || leakage.normalized_prompt_overlaps > 0 {
            self.warnings.push(format!(
                "DATA LEAKAGE: {} exact + {} normalized eval prompt(s) ({:.1}% of {} eval \
                 examples) also appear in the training set — validation metrics will be inflated.",
                leakage.exact_prompt_overlaps,
                leakage.normalized_prompt_overlaps,
                leakage.overlap_ratio * 100.0,
                leakage.eval_examples,
            ));
        }
        if leakage.length_shift_pct >= 30.0 {
            self.warnings.push(format!(
                "DISTRIBUTION SHIFT: train mean length ({:.0} tok) differs {:.0}% from eval \
                 ({:.0} tok) — check sampling balance to avoid domain drift.",
                leakage.train_mean_tokens, leakage.length_shift_pct, leakage.eval_mean_tokens,
            ));
        }
        self.leakage = Some(leakage);
    }
    /// Formats a concise human-readable diagnostic report with an ASCII length histogram.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn format_report(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "tensa data inspect | kind={:?} | examples={} | target_max_seq_len={}",
            self.detected_kind, self.valid_examples, self.target_max_seq_len
        );
        let _ = writeln!(
            s,
            "  Tokens      : {} total / {} supervised ({:.1}% supervised)",
            self.total_tokens,
            self.total_supervised_tokens,
            self.supervised_ratio * 100.0
        );
        let _ = writeln!(
            s,
            "  Length dist : min={} | p50={} | p90={} | p95={} | p99={} | max={}",
            self.min_len, self.p50_len, self.p90_len, self.p95_len, self.p99_len, self.max_len
        );
        let _ = writeln!(
            s,
            "  Truncation  : {} / {} ({:.1}%) exceed {} tok (wiped assistant replies: {})",
            self.truncated_examples,
            self.valid_examples,
            self.truncated_ratio * 100.0,
            self.target_max_seq_len,
            self.wiped_supervised_on_truncate,
        );
        let _ = writeln!(
            s,
            "  Duplicates  : {} exact duplicate example(s) | suggested --max-seq-len {}",
            self.duplicate_examples, self.recommended_max_seq_len
        );

        let max_bucket = self
            .length_histogram
            .iter()
            .map(|(_, c)| *c)
            .max()
            .unwrap_or(1)
            .max(1);
        let _ = writeln!(s, "  Length histogram:");
        for (label, count) in &self.length_histogram {
            if *count == 0 {
                continue;
            }
            let bar_len = ((*count * 28) / max_bucket).max(1);
            let bar = "#".repeat(bar_len);
            let _ = writeln!(s, "    {label:>10} : {bar:<28} {count}");
        }

        if let Some(ref leak) = self.leakage {
            let _ = writeln!(
                s,
                "  Leakage     : {} exact / {} normalized overlap(s) out of {} eval examples \
                 ({:.1}%)",
                leak.exact_prompt_overlaps,
                leak.normalized_prompt_overlaps,
                leak.eval_examples,
                leak.overlap_ratio * 100.0,
            );
            for sample in &leak.sample_leaked_prompts {
                let _ = writeln!(s, "    leaked prompt: {sample}");
            }
        }

        if self.warnings.is_empty() {
            let _ = writeln!(
                s,
                "  Health      : OK — no critical dataset issues detected."
            );
        } else {
            let _ = writeln!(s, "  Warnings    :");
            for w in &self.warnings {
                let _ = writeln!(s, "    - {w}");
            }
        }
        s
    }
}

fn percentile(sorted: &[usize], pct: usize) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1).saturating_mul(pct)) / 100;
    sorted.get(idx).copied().unwrap_or(0)
}

fn suggest_max_seq_len(p95: usize) -> usize {
    for candidate in [128, 256, 512, 1024, 2048, 4096, 8192] {
        if p95 <= candidate {
            return candidate;
        }
    }
    8192
}

/// Zero-GPU fast estimator that samples up to 200 rows from `source_path`, measures their true
/// tokenized `p95` sequence length using `model_dir`'s tokenizer & chat template, and returns
/// `Some((recommended_max_seq_len, p95_len))` bounded safely by `vram_budget_bytes`.
#[must_use]
pub fn estimate_auto_max_seq_len(
    source_path: &Path,
    model_dir: &Path,
    vram_budget_bytes: usize,
) -> Option<(usize, usize)> {
    const GIB: usize = 1024 * 1024 * 1024;
    let budget_cap = if vram_budget_bytes == 0 || vram_budget_bytes >= 20 * GIB {
        2048
    } else if vram_budget_bytes >= 12 * GIB {
        1024
    } else {
        512
    };

    if crate::tok_cache::is_tok_safetensors_path(source_path) {
        let ds = crate::tok_cache::TokenizedDataset::open_mmap(source_path).ok()?;
        let p95 = ds.meta().p95_len;
        let rec = suggest_max_seq_len(p95).clamp(256, budget_cap);
        return Some((rec, p95));
    }

    let tok_path = model_dir.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path).ok()?;
    let template = ChatTemplate::load_from_dir(model_dir);
    let eos = CausalLmConfig::from_file(&model_dir.join("config.json"))
        .ok()
        .and_then(|c| c.eos_token_ids.first().copied());

    let prev = preview_dataset_samples(source_path, 20).ok()?;
    if prev.samples.is_empty() {
        return None;
    }

    let mut lengths = Vec::with_capacity(prev.samples.len());
    for (p, c) in &prev.samples {
        let val = serde_json::json!({"prompt": p, "completion": c});
        if let Ok(exs) = tokenize_raw_json_value(&val, &tokenizer, &template, eos) {
            for ex in exs {
                lengths.push(ex.seq_len());
            }
        }
    }
    if lengths.is_empty() {
        return None;
    }
    lengths.sort_unstable();
    let p95 = percentile(&lengths, 95);
    let rec = suggest_max_seq_len(p95).clamp(256, budget_cap);
    Some((rec, p95))
}

/// Inspects an SFT dataset against `tokenizer`, `template`, and `target_max_seq_len`.
///
/// Tokenizes with no length cap (`max_seq_len = 0`) so true sequence lengths, exact truncation
/// impact, and wiped assistant completions are measured accurately.
///
/// # Errors
///
/// Returns [`LmTrainError`] if the dataset cannot be loaded.
#[allow(clippy::cast_precision_loss)]
pub fn inspect_sft_dataset(
    source_path: &Path,
    tokenizer: &Tokenizer,
    template: &ChatTemplate,
    eos_token_id: Option<u32>,
    target_max_seq_len: usize,
) -> Result<DatasetInspectionReport> {
    let detected_kind = detect_dataset_kind(source_path)?;
    // Load untruncated (`max_seq_len = 0`) to measure true token distribution.
    let examples = load_sft_dataset(source_path, tokenizer, template, eos_token_id, 0)?;
    Ok(analyze_tokenized_examples(
        detected_kind,
        &examples,
        target_max_seq_len.max(16),
    ))
}

/// Zero-GPU convenience helper loading only `tokenizer.json`, chat template, and `config.json`
/// from `model_dir` to inspect `source_path`.
///
/// # Errors
///
/// Returns [`LmTrainError`] on missing tokenizer or invalid dataset.
pub fn inspect_sft_dataset_from_model_dir(
    source_path: &Path,
    model_dir: &Path,
    target_max_seq_len: usize,
) -> Result<DatasetInspectionReport> {
    inspect_sft_dataset_with_eval_from_model_dir(source_path, None, model_dir, target_max_seq_len)
}

/// Zero-GPU dataset audit supporting an optional held-out `--eval-data` path to check for
/// train/eval prompt leakage alongside length, truncation, and duplication diagnostics.
///
/// # Errors
///
/// Returns [`LmTrainError`] on missing tokenizer or invalid train/eval dataset.
pub fn inspect_sft_dataset_with_eval_from_model_dir(
    source_path: &Path,
    eval_path: Option<&Path>,
    model_dir: &Path,
    target_max_seq_len: usize,
) -> Result<DatasetInspectionReport> {
    let tok_path = model_dir.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
        LmTrainError::Tokenizer(format!("failed loading `{}`: {e}", tok_path.display()))
    })?;
    let template = ChatTemplate::load_from_dir(model_dir);
    let eos = CausalLmConfig::from_file(&model_dir.join("config.json"))
        .ok()
        .and_then(|c| c.eos_token_ids.first().copied());
    let detected_kind = detect_dataset_kind(source_path)?;
    let train_examples = load_sft_dataset(source_path, &tokenizer, &template, eos, 0)?;
    let mut report =
        analyze_tokenized_examples(detected_kind, &train_examples, target_max_seq_len.max(16));
    if let Some(ev_path) = eval_path {
        let eval_examples = load_sft_dataset(ev_path, &tokenizer, &template, eos, 0)?;
        let leakage = check_train_eval_leakage(&train_examples, &eval_examples, &tokenizer);
        report.attach_leakage(leakage);
    }
    Ok(report)
}

fn prompt_prefix_ids(ex: &CausalExample) -> &[u32] {
    let Some(first_sup) = ex.targets.iter().position(|&t| t != CCE_IGNORE_INDEX) else {
        return &ex.input_ids;
    };
    let end = (first_sup + 1).min(ex.input_ids.len());
    &ex.input_ids[..end]
}

fn normalize_prompt_text(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn hash_token_slice(tokens: &[u32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for &id in tokens {
        h.update(&id.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// Checks for prompt overlap / data leakage between `train` and `eval` sets via both exact
/// tokenized prompt prefix hashing and whitespace/case-normalized decoded prompt comparison.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn check_train_eval_leakage(
    train: &[CausalExample],
    eval: &[CausalExample],
    tokenizer: &Tokenizer,
) -> LeakageReport {
    let mut train_exact: HashSet<[u8; 32]> = HashSet::with_capacity(train.len());
    let mut train_norm: HashSet<[u8; 32]> = HashSet::with_capacity(train.len());

    for ex in train {
        let prefix = prompt_prefix_ids(ex);
        train_exact.insert(hash_token_slice(prefix));
        if let Ok(decoded) = tokenizer.decode(prefix, true) {
            let norm = normalize_prompt_text(&decoded);
            if !norm.is_empty() {
                train_norm.insert(*blake3::hash(norm.as_bytes()).as_bytes());
            }
        }
    }

    let mut exact_prompt_overlaps = 0_usize;
    let mut normalized_prompt_overlaps = 0_usize;
    let mut any_overlaps = 0_usize;
    let mut sample_leaked_prompts = Vec::new();

    for ex in eval {
        let prefix = prompt_prefix_ids(ex);
        let exact_hit = train_exact.contains(&hash_token_slice(prefix));
        let decoded = tokenizer.decode(prefix, true).unwrap_or_default();
        let norm = normalize_prompt_text(&decoded);
        let norm_hit =
            !norm.is_empty() && train_norm.contains(blake3::hash(norm.as_bytes()).as_bytes());

        if exact_hit {
            exact_prompt_overlaps += 1;
        }
        if norm_hit {
            normalized_prompt_overlaps += 1;
        }
        if exact_hit || norm_hit {
            any_overlaps += 1;
            if sample_leaked_prompts.len() < 5 {
                let preview = decoded.replace(['\n', '\r'], " ");
                let trimmed = preview.trim();
                let snippet: String = if trimmed.chars().count() <= 90 {
                    trimmed.to_owned()
                } else {
                    format!("{}...", trimmed.chars().take(90).collect::<String>())
                };
                sample_leaked_prompts.push(snippet);
            }
        }
    }

    let overlap_ratio = if eval.is_empty() {
        0.0
    } else {
        any_overlaps as f64 / eval.len() as f64
    };

    let train_mean_tokens = if train.is_empty() {
        0.0
    } else {
        train.iter().map(CausalExample::seq_len).sum::<usize>() as f64 / train.len() as f64
    };
    let eval_mean_tokens = if eval.is_empty() {
        0.0
    } else {
        eval.iter().map(CausalExample::seq_len).sum::<usize>() as f64 / eval.len() as f64
    };
    let length_shift_pct = if eval_mean_tokens > 0.0 && train_mean_tokens > 0.0 {
        ((train_mean_tokens - eval_mean_tokens).abs() / eval_mean_tokens) * 100.0
    } else {
        0.0
    };

    LeakageReport {
        eval_examples: eval.len(),
        exact_prompt_overlaps,
        normalized_prompt_overlaps,
        overlap_ratio,
        sample_leaked_prompts,
        train_mean_tokens,
        eval_mean_tokens,
        length_shift_pct,
    }
}

/// Computes full quality statistics directly over a slice of tokenized [`CausalExample`]s.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn analyze_tokenized_examples(
    detected_kind: DetectedDatasetKind,
    examples: &[CausalExample],
    target_max_seq_len: usize,
) -> DatasetInspectionReport {
    let valid_examples = examples.len();
    let mut lengths = Vec::with_capacity(valid_examples);
    let mut total_tokens = 0_usize;
    let mut total_supervised_tokens = 0_usize;
    let mut truncated_examples = 0_usize;
    let mut wiped_supervised_on_truncate = 0_usize;
    let mut duplicate_examples = 0_usize;
    let mut seen_hashes: HashSet<[u8; 32]> = HashSet::with_capacity(valid_examples);

    let mut b_64 = 0_usize;
    let mut b_128 = 0_usize;
    let mut b_256 = 0_usize;
    let mut b_512 = 0_usize;
    let mut b_1024 = 0_usize;
    let mut b_2048 = 0_usize;
    let mut b_gt = 0_usize;

    for ex in examples {
        let len = ex.seq_len();
        lengths.push(len);
        total_tokens = total_tokens.saturating_add(len);
        total_supervised_tokens = total_supervised_tokens.saturating_add(ex.supervised_tokens());

        if len > target_max_seq_len {
            truncated_examples += 1;
            let keep = target_max_seq_len.saturating_sub(1);
            let sup_within_cap = ex
                .targets
                .iter()
                .take(keep)
                .filter(|&&t| t != CCE_IGNORE_INDEX)
                .count();
            if sup_within_cap == 0 {
                wiped_supervised_on_truncate += 1;
            }
        }

        let mut h = blake3::Hasher::new();
        for &id in &ex.input_ids {
            h.update(&id.to_le_bytes());
        }
        h.update(b"|");
        for &t in &ex.targets {
            h.update(&t.to_le_bytes());
        }
        if !seen_hashes.insert(*h.finalize().as_bytes()) {
            duplicate_examples += 1;
        }

        match len {
            0..=64 => b_64 += 1,
            65..=128 => b_128 += 1,
            129..=256 => b_256 += 1,
            257..=512 => b_512 += 1,
            513..=1024 => b_1024 += 1,
            1025..=2048 => b_2048 += 1,
            _ => b_gt += 1,
        }
    }

    lengths.sort_unstable();
    let min_len = lengths.first().copied().unwrap_or(0);
    let p50_len = percentile(&lengths, 50);
    let p90_len = percentile(&lengths, 90);
    let p95_len = percentile(&lengths, 95);
    let p99_len = percentile(&lengths, 99);
    let max_len = lengths.last().copied().unwrap_or(0);
    let recommended_max_seq_len = suggest_max_seq_len(p95_len);

    let truncated_ratio = if valid_examples > 0 {
        truncated_examples as f64 / valid_examples as f64
    } else {
        0.0
    };
    let supervised_ratio = if total_tokens > 0 {
        total_supervised_tokens as f64 / total_tokens as f64
    } else {
        0.0
    };

    let mut warnings = Vec::new();
    if valid_examples < 20 {
        warnings.push(format!(
            "Only {valid_examples} examples — small datasets overfit quickly; aim for 30–100+ \
             diverse examples."
        ));
    }
    if wiped_supervised_on_truncate > 0 {
        warnings.push(format!(
            "{wiped_supervised_on_truncate} example(s) lose 100% of their assistant reply at \
             --max-seq-len {target_max_seq_len}; raise --max-seq-len to {recommended_max_seq_len}."
        ));
    } else if truncated_ratio > 0.10 {
        warnings.push(format!(
            "{:.1}% of examples exceed --max-seq-len {target_max_seq_len}; consider --max-seq-len \
             {recommended_max_seq_len}.",
            truncated_ratio * 100.0
        ));
    }
    if duplicate_examples > 0 && (duplicate_examples as f64 / valid_examples.max(1) as f64) > 0.05 {
        warnings.push(format!(
            "{duplicate_examples} exact duplicate examples ({:.1}%); run with --fix-out \
             clean.jsonl to deduplicate.",
            (duplicate_examples as f64 / valid_examples.max(1) as f64) * 100.0
        ));
    }
    if supervised_ratio < 0.08 && valid_examples > 0 {
        warnings.push(format!(
            "Only {:.1}% of tokens are supervised (very long prompts vs tiny replies); check chat \
             template masking.",
            supervised_ratio * 100.0
        ));
    }

    let length_histogram = vec![
        ("<=64".to_owned(), b_64),
        ("65..128".to_owned(), b_128),
        ("129..256".to_owned(), b_256),
        ("257..512".to_owned(), b_512),
        ("513..1024".to_owned(), b_1024),
        ("1025..2048".to_owned(), b_2048),
        (">2048".to_owned(), b_gt),
    ];

    DatasetInspectionReport {
        detected_kind,
        target_max_seq_len,
        valid_examples,
        truncated_examples,
        truncated_ratio,
        wiped_supervised_on_truncate,
        duplicate_examples,
        total_tokens,
        total_supervised_tokens,
        supervised_ratio,
        min_len,
        p50_len,
        p90_len,
        p95_len,
        p99_len,
        max_len,
        recommended_max_seq_len,
        length_histogram,
        leakage: None,
        warnings,
    }
}

/// Summary returned by [`dedup_jsonl_file`] and [`clean_sft_dataset_to_jsonl`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanDatasetSummary {
    /// Total non-empty input rows read.
    pub input_rows: usize,
    /// Unique valid rows written to `out_path`.
    pub kept_rows: usize,
    /// Duplicate rows removed.
    pub removed_duplicates: usize,
    /// Malformed or empty rows removed.
    pub removed_malformed: usize,
    /// Rows exceeding `--max-seq-len` dropped when `--drop-truncated` is enabled.
    #[serde(default)]
    pub removed_truncated: usize,
}

fn canonical_json_string(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = String::from("{");
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{}:{}",
                    serde_json::to_string(k).unwrap_or_default(),
                    canonical_json_string(v)
                );
            }
            out.push('}');
            out
        }
        serde_json::Value::Array(arr) => {
            let mut out = String::from("[");
            for (i, v) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&canonical_json_string(v));
            }
            out.push(']');
            out
        }
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// Cleans a JSONL dataset by dropping malformed JSON lines and exact duplicate lines, writing the
/// cleaned JSONL atomically to `out_path`.
///
/// # Errors
///
/// Propagates filesystem read/write errors.
#[allow(clippy::disallowed_methods)]
pub fn dedup_jsonl_file(source_path: &Path, out_path: &Path) -> Result<CleanDatasetSummary> {
    let raw = fs::read_to_string(source_path)?;
    let mut seen: HashSet<[u8; 32]> = HashSet::new();
    let mut kept = String::new();
    let mut input_rows = 0_usize;
    let mut kept_rows = 0_usize;
    let mut removed_duplicates = 0_usize;
    let mut removed_malformed = 0_usize;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        input_rows += 1;
        let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            removed_malformed += 1;
            continue;
        };
        if !val.is_object() {
            removed_malformed += 1;
            continue;
        }
        let canonical = canonical_json_string(&val);
        let digest = *blake3::hash(canonical.as_bytes()).as_bytes();
        if !seen.insert(digest) {
            removed_duplicates += 1;
            continue;
        }
        kept.push_str(&canonical);
        kept.push('\n');
        kept_rows += 1;
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = out_path.with_extension("clean.tmp");
    fs::write(&tmp, kept)?;
    fs::rename(&tmp, out_path)?;

    Ok(CleanDatasetSummary {
        input_rows,
        kept_rows,
        removed_duplicates,
        removed_malformed,
        removed_truncated: 0,
    })
}

/// Cleans any supported SFT dataset (`.parquet` file or shard directory, `.csv`, `.tsv`, or
/// `.jsonl`) into an atomically written, canonically deduplicated JSONL file at `out_path`.
///
/// When `drop_over_seq_len` is `Some((max_seq_len, model_dir))`, also tokenizes each row using
/// `model_dir`'s tokenizer & chat template and drops rows whose untruncated sequence exceeds
/// `max_seq_len` (or that yield zero supervised tokens).
///
/// # Errors
///
/// Propagates dataset parsing, tokenizer loading, or filesystem write errors.
#[allow(clippy::disallowed_methods)]
pub fn clean_sft_dataset_to_jsonl(
    source_path: &Path,
    out_path: &Path,
    drop_over_seq_len: Option<(usize, &Path)>,
) -> Result<CleanDatasetSummary> {
    let (input_rows, mut removed_malformed, valid_objects) =
        extract_raw_sft_json_rows(source_path)?;

    let len_filter = if let Some((cap, model_dir)) = drop_over_seq_len {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            LmTrainError::Tokenizer(format!("failed loading `{}`: {e}", tok_path.display()))
        })?;
        let template = ChatTemplate::load_from_dir(model_dir);
        let eos = CausalLmConfig::from_file(&model_dir.join("config.json"))
            .ok()
            .and_then(|c| c.eos_token_ids.first().copied());
        Some((cap.max(16), tokenizer, template, eos))
    } else {
        None
    };

    let mut seen: HashSet<[u8; 32]> = HashSet::with_capacity(valid_objects.len());
    let mut kept = String::new();
    let mut kept_rows = 0_usize;
    let mut removed_duplicates = 0_usize;
    let mut removed_truncated = 0_usize;

    for val in valid_objects {
        let canonical = canonical_json_string(&val);
        let digest = *blake3::hash(canonical.as_bytes()).as_bytes();
        if !seen.insert(digest) {
            removed_duplicates += 1;
            continue;
        }
        if let Some((cap, ref tok, ref tpl, eos)) = len_filter {
            match tokenize_raw_json_value(&val, tok, tpl, eos) {
                Ok(examples) if !examples.is_empty() => {
                    let any_sup = examples.iter().any(|e| e.supervised_tokens() > 0);
                    if !any_sup {
                        removed_malformed += 1;
                        continue;
                    }
                    if examples.iter().any(|e| e.seq_len() > cap) {
                        removed_truncated += 1;
                        continue;
                    }
                }
                _ => {
                    removed_malformed += 1;
                    continue;
                }
            }
        }
        kept.push_str(&canonical);
        kept.push('\n');
        kept_rows += 1;
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = out_path.with_extension("clean.tmp");
    fs::write(&tmp, kept)?;
    fs::rename(&tmp, out_path)?;

    Ok(CleanDatasetSummary {
        input_rows,
        kept_rows,
        removed_duplicates,
        removed_malformed,
        removed_truncated,
    })
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    fn test_wordlevel_tokenizer() -> Tokenizer {
        use tokenizers::{
            Tokenizer as HfTokenizer, models::wordlevel::WordLevel,
            pre_tokenizers::whitespace::Whitespace,
        };
        let vocab = [
            "<unk>", "hello", "world", "Hello", "foo", "bar", "baz", "answer", "yes", "no",
        ]
        .iter()
        .enumerate()
        .map(|(idx, tok)| ((*tok).to_owned(), u32::try_from(idx).unwrap()))
        .collect();
        let wl = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_owned())
            .build()
            .unwrap();
        let mut tok = HfTokenizer::new(wl);
        tok.with_pre_tokenizer(Some(Whitespace));
        tok
    }

    #[test]
    fn test_should_detect_truncation_wiped_assistant_and_duplicates() {
        let short_ex = CausalExample::from_prompt_completion(&[1, 2, 3], &[4, 5, 6], 0).unwrap();
        // Long prompt (30 tokens) + 5 completion tokens -> at max_seq_len=24, assistant is wiped!
        let long_prompt: Vec<u32> = (10..40).collect();
        let long_ex =
            CausalExample::from_prompt_completion(&long_prompt, &[100, 101, 102, 103, 104], 0)
                .unwrap();

        let examples = vec![short_ex.clone(), short_ex, long_ex];
        let rep = analyze_tokenized_examples(DetectedDatasetKind::Sft, &examples, 24);
        assert_eq!(rep.valid_examples, 3);
        assert_eq!(rep.duplicate_examples, 1);
        assert_eq!(rep.truncated_examples, 1);
        assert_eq!(rep.wiped_supervised_on_truncate, 1);
        assert!(rep.warnings.iter().any(|w| w.contains("100%")));
        assert!(rep.format_report().contains("Length histogram:"));
    }

    #[test]
    fn test_should_dedup_and_clean_malformed_jsonl() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("raw.jsonl");
        let dst = dir.path().join("clean.jsonl");
        fs::write(
            &src,
            concat!(
                "{\"prompt\":\"a\",\"completion\":\"b\"}\n",
                "{\"completion\":\"b\",\"prompt\":\"a\"}\n",
                "not json\n",
                "{\"prompt\":\"c\",\"completion\":\"d\"}\n"
            ),
        )
        .unwrap();
        let summary = dedup_jsonl_file(&src, &dst).unwrap();
        assert_eq!(summary.input_rows, 4);
        assert_eq!(summary.kept_rows, 2);
        assert_eq!(summary.removed_duplicates, 1);
        assert_eq!(summary.removed_malformed, 1);
    }

    #[test]
    fn test_should_detect_exact_and_normalized_train_eval_leakage() {
        let tok = test_wordlevel_tokenizer();
        // Train prompt: "hello world" (ids [1, 2])
        let train = vec![
            CausalExample::from_prompt_completion(&[1, 2], &[8], 0).unwrap(),
            CausalExample::from_prompt_completion(&[4, 5], &[9], 0).unwrap(),
        ];
        // Eval:
        // 0: exact match [1, 2]
        // 1: case-changed "Hello world" -> ids [3, 2] (not exact token match, IS normalized match)
        // 2: clean prompt "bar baz" -> ids [5, 6]
        let eval = vec![
            CausalExample::from_prompt_completion(&[1, 2], &[8], 0).unwrap(),
            CausalExample::from_prompt_completion(&[3, 2], &[8], 0).unwrap(),
            CausalExample::from_prompt_completion(&[5, 6], &[9], 0).unwrap(),
        ];
        let leak = check_train_eval_leakage(&train, &eval, &tok);
        assert_eq!(leak.eval_examples, 3);
        assert_eq!(leak.exact_prompt_overlaps, 1);
        assert_eq!(leak.normalized_prompt_overlaps, 2);
        assert!((leak.overlap_ratio - (2.0 / 3.0)).abs() < 1e-6);
        assert_eq!(leak.sample_leaked_prompts.len(), 2);

        let mut rep = analyze_tokenized_examples(DetectedDatasetKind::Sft, &train, 64);
        rep.attach_leakage(leak);
        assert!(rep.warnings.iter().any(|w| w.contains("DATA LEAKAGE")));
        assert!(rep.format_report().contains("Leakage"));
    }

    #[test]
    fn test_should_clean_csv_and_drop_truncated_rows() {
        let dir = tempfile::tempdir().unwrap();
        let model_dir = dir.path().join("model");
        fs::create_dir_all(&model_dir).unwrap();
        let tok = test_wordlevel_tokenizer();
        tok.save(model_dir.join("tokenizer.json"), false).unwrap();

        let csv_src = dir.path().join("raw.csv");
        let clean_dst = dir.path().join("clean.jsonl");
        let long_prompt = "hello ".repeat(30);
        fs::write(
            &csv_src,
            format!(
                "prompt,completion\nhello world,yes\nhello world,yes\n,missing \
                 prompt\n{long_prompt},no\nfoo bar,yes\n"
            ),
        )
        .unwrap();

        let summary =
            clean_sft_dataset_to_jsonl(&csv_src, &clean_dst, Some((16, &model_dir))).unwrap();
        assert_eq!(summary.input_rows, 5);
        assert_eq!(summary.removed_duplicates, 1);
        assert_eq!(summary.removed_malformed, 1);
        assert_eq!(summary.removed_truncated, 1);
        assert_eq!(summary.kept_rows, 2);

        // Adaptive max_seq_len estimator should scale up for long prompts when VRAM permits.
        let long_csv = dir.path().join("long.csv");
        let huge = "hello ".repeat(700);
        fs::write(&long_csv, format!("prompt,completion\n{huge},yes\n")).unwrap();
        let (rec, p95) =
            estimate_auto_max_seq_len(&long_csv, &model_dir, 24 * 1024 * 1024 * 1024).unwrap();
        assert!(p95 >= 700);
        assert_eq!(rec, 1024);
    }
}
