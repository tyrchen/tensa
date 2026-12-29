//! Inference-driven synthetic data factory (`clade:DES-556` §1, `clade:PLAN-127` Phase 1).
//!
//! Turns Best-of-N model completions (optionally constrained by `crates/guidance` / JSON Schema)
//! into four zero-leakage training & evaluation artifacts in one pass:
//! - `sft.jsonl`: verified highest-scoring prompt/completion pairs
//! - `eval.jsonl`: deterministic held-out evaluation split with zero exact prompt overlap
//! - `dpo.jsonl`: `(prompt, chosen, rejected)` preference pairs mined from high-vs-low candidates
//! - `grpo.jsonl`: medium-difficulty prompts (`pass_rate ∈ [min, max]`) ideal for rule-based RL
//! - `manifest.json`: cryptographic SHA-256 summary and hygiene metrics
#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, HashSet},
    fs,
    io::Write,
    path::Path,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    artifact::sha256_hex_bytes,
    error::{LmTrainError, Result},
    lora::SplitMix64,
    reward::RewardVerifier,
};

const DEDUP_HASH_DIMS: usize = 512;
const MAX_BATCH_PROMPTS: usize = 100_000;
const MAX_CANDIDATES_PER_PROMPT: usize = 64;
const MAX_JSONL_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Configuration for [`run_synth_factory`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SynthFactoryConfig {
    /// Deterministic verifier specification (`exact`, `contains`, `json`, `json-keys:...`,
    /// `regex:...`, `json-schema:<path>`). Ignored when [`Self::inline_schema`] is set.
    #[serde(default = "default_verifier")]
    pub verifier_spec: String,
    /// Optional inline JSON Schema object; when supplied, enforces strict JSON Schema validation
    /// without requiring an external file on disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_schema: Option<Value>,
    /// Minimum passing score threshold (`0.0..=1.0`, defaults to `0.5`).
    #[serde(default = "default_pass_threshold")]
    pub pass_threshold: f64,
    /// Minimum score gap between chosen and rejected candidates to emit a DPO pair.
    #[serde(default = "default_dpo_margin")]
    pub dpo_min_margin: f64,
    /// Semantic cosine similarity threshold above which two prompts are treated as near-duplicates
    /// (`0.5..=1.0`, defaults to `0.88`).
    #[serde(default = "default_dedup_threshold")]
    pub dedup_threshold: f64,
    /// Fraction of verified SFT examples reserved for held-out `eval.jsonl` (`0.0..=0.5`).
    #[serde(default = "default_eval_fraction")]
    pub eval_fraction: f64,
    /// Lower bound on per-prompt pass rate for inclusion in `grpo.jsonl` (defaults to `0.15`).
    #[serde(default = "default_grpo_min")]
    pub grpo_min_pass_rate: f64,
    /// Upper bound on per-prompt pass rate for inclusion in `grpo.jsonl` (defaults to `0.85`).
    #[serde(default = "default_grpo_max")]
    pub grpo_max_pass_rate: f64,
    /// Deterministic PRNG seed for train/eval splitting.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Subprocess timeout in milliseconds for external verifiers.
    #[serde(default = "default_timeout_ms")]
    pub verifier_timeout_ms: u64,
}

fn default_verifier() -> String {
    "json".to_owned()
}
const fn default_pass_threshold() -> f64 {
    0.5
}
const fn default_dpo_margin() -> f64 {
    0.25
}
const fn default_dedup_threshold() -> f64 {
    0.88
}
const fn default_eval_fraction() -> f64 {
    0.1
}
const fn default_grpo_min() -> f64 {
    0.15
}
const fn default_grpo_max() -> f64 {
    0.85
}
const fn default_seed() -> u64 {
    42
}
const fn default_timeout_ms() -> u64 {
    5_000
}

impl Default for SynthFactoryConfig {
    fn default() -> Self {
        Self {
            verifier_spec: default_verifier(),
            inline_schema: None,
            pass_threshold: default_pass_threshold(),
            dpo_min_margin: default_dpo_margin(),
            dedup_threshold: default_dedup_threshold(),
            eval_fraction: default_eval_fraction(),
            grpo_min_pass_rate: default_grpo_min(),
            grpo_max_pass_rate: default_grpo_max(),
            seed: default_seed(),
            verifier_timeout_ms: default_timeout_ms(),
        }
    }
}

impl SynthFactoryConfig {
    /// Validates numeric ranges and invariants before running the factory.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on out-of-range thresholds or empty verifier spec.
    pub fn validate(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.pass_threshold) {
            return Err(LmTrainError::InvalidInput(
                "passThreshold must be in 0.0..=1.0".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&self.dpo_min_margin) {
            return Err(LmTrainError::InvalidInput(
                "dpoMinMargin must be in 0.0..=1.0".to_owned(),
            ));
        }
        if !(0.5..=1.0).contains(&self.dedup_threshold) {
            return Err(LmTrainError::InvalidInput(
                "dedupThreshold must be in 0.5..=1.0".to_owned(),
            ));
        }
        if !(0.0..=0.5).contains(&self.eval_fraction) {
            return Err(LmTrainError::InvalidInput(
                "evalFraction must be in 0.0..=0.5".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&self.grpo_min_pass_rate)
            || !(0.0..=1.0).contains(&self.grpo_max_pass_rate)
            || self.grpo_min_pass_rate > self.grpo_max_pass_rate
        {
            return Err(LmTrainError::InvalidInput(
                "grpo pass rate bounds must satisfy 0.0 <= min <= max <= 1.0".to_owned(),
            ));
        }
        if self.inline_schema.is_none() && self.verifier_spec.trim().is_empty() {
            return Err(LmTrainError::InvalidInput(
                "verifierSpec must not be empty when inlineSchema is omitted".to_owned(),
            ));
        }
        Ok(())
    }
}

/// One candidate completion sampled for a prompt (Best-of-N rollout).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SynthCandidate {
    /// Model-generated completion text.
    pub completion: String,
    /// Optional precomputed verifier score (when omitted, [`RewardVerifier`] computes it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

/// One prompt with its Best-of-N candidate rollouts and optional reference answer / embedding.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SynthPromptBatch {
    /// Input prompt text.
    pub prompt: String,
    /// Optional ground-truth answer used by `exact` / `contains` verifiers and GRPO export.
    #[serde(default)]
    pub answer: String,
    /// Best-of-N sampled completions.
    pub candidates: Vec<SynthCandidate>,
    /// Optional dense embedding (e.g. from `tensa-server` `/v1/embeddings`); when omitted, a
    /// deterministic hashed char+word n-gram unit vector is used for semantic deduplication.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

/// Output summary and SHA-256 manifest returned by [`run_synth_factory`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SynthFactoryReport {
    /// Total input prompt groups received.
    pub input_prompts: usize,
    /// Total candidate completions evaluated.
    pub total_candidates: usize,
    /// Prompts removed by semantic cosine deduplication.
    pub deduplicated_prompts: usize,
    /// Fraction of all candidates that passed the verifier (`0.0..=1.0`).
    pub candidate_pass_rate: f64,
    /// Verified training SFT examples written to `sft.jsonl`.
    pub sft_examples: usize,
    /// Held-out zero-leakage evaluation examples written to `eval.jsonl`.
    pub eval_examples: usize,
    /// Preference pairs `(prompt, chosen, rejected)` written to `dpo.jsonl`.
    pub dpo_pairs: usize,
    /// Medium-difficulty prompts written to `grpo.jsonl`.
    pub grpo_prompts: usize,
    /// Output file paths.
    pub sft_path: String,
    /// Held-out evaluation JSONL path.
    pub eval_path: String,
    /// DPO preference JSONL path.
    pub dpo_path: String,
    /// GRPO prompt JSONL path.
    pub grpo_path: String,
    /// Manifest JSON path.
    pub manifest_path: String,
    /// SHA-256 hex digest per generated file name.
    pub file_sha256: HashMap<String, String>,
}

/// Computes a deterministic L2-normalized hashed feature vector combining word unigrams/bigrams
/// and character 3-grams so semantic deduplication works out-of-the-box with zero external models.
#[must_use]
pub fn deterministic_text_embedding(text: &str) -> Vec<f32> {
    let mut vec = vec![0.0_f32; DEDUP_HASH_DIMS];
    let lower = text.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return vec;
    }

    let hash_into = |slot_vec: &mut [f32], bytes: &[u8], weight: f32| {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        let idx = (h as usize) % DEDUP_HASH_DIMS;
        let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
        if let Some(cell) = slot_vec.get_mut(idx) {
            *cell += sign * weight;
        }
    };

    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    for w in &words {
        hash_into(&mut vec, w.as_bytes(), 1.5);
    }
    for pair in words.windows(2) {
        let bi = format!("{} {}", pair[0], pair[1]);
        hash_into(&mut vec, bi.as_bytes(), 1.0);
    }
    let chars: Vec<char> = lower.chars().collect();
    for tri in chars.windows(3) {
        let mut buf = [0u8; 12];
        let mut pos = 0usize;
        for &ch in tri {
            let enc = ch.encode_utf8(&mut buf[pos..]);
            pos += enc.len();
        }
        hash_into(&mut vec, &buf[..pos], 0.5);
    }

    normalize_l2(&mut vec);
    vec
}

fn normalize_l2(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = norm_sq.sqrt().recip();
        for x in v {
            *x *= inv;
        }
    }
}

/// Computes cosine similarity between two equal-length vectors (`0.0` on empty/mismatched slices).
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

#[derive(Debug, Serialize)]
struct SftRow<'a> {
    prompt: &'a str,
    completion: &'a str,
}

#[derive(Debug, Serialize)]
struct DpoRow<'a> {
    prompt: &'a str,
    chosen: &'a str,
    rejected: &'a str,
}

#[derive(Debug, Serialize)]
struct GrpoRow<'a> {
    prompt: &'a str,
    answer: &'a str,
}

/// Executes the inference-driven synthetic data factory over `batches`, performing verification,
/// semantic deduplication, four-way splitting, and writing `sft.jsonl`, `eval.jsonl`, `dpo.jsonl`,
/// `grpo.jsonl`, and `manifest.json` under `out_dir`.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on invalid configuration, oversized batch, or bad
/// verifier spec, and propagates filesystem I/O errors.
#[allow(clippy::disallowed_methods)]
pub fn run_synth_factory(
    batches: &[SynthPromptBatch],
    out_dir: &Path,
    cfg: &SynthFactoryConfig,
) -> Result<SynthFactoryReport> {
    cfg.validate()?;
    if batches.is_empty() || batches.len() > MAX_BATCH_PROMPTS {
        return Err(LmTrainError::InvalidInput(format!(
            "batches must contain 1..={MAX_BATCH_PROMPTS} prompt groups"
        )));
    }

    let verifier = match &cfg.inline_schema {
        Some(schema) => RewardVerifier::JsonSchema(schema.clone()),
        None => RewardVerifier::from_spec(&cfg.verifier_spec, cfg.verifier_timeout_ms)?,
    };

    // Step 1: Semantic cosine deduplication on prompt embeddings.
    let mut kept_embeddings: Vec<Vec<f32>> = Vec::with_capacity(batches.len());
    let mut exact_prompts: HashSet<String> = HashSet::new();
    let mut unique_batches: Vec<&SynthPromptBatch> = Vec::with_capacity(batches.len());
    let mut deduplicated_prompts = 0usize;

    for batch in batches {
        let norm_prompt = batch.prompt.trim();
        if norm_prompt.is_empty() {
            deduplicated_prompts += 1;
            continue;
        }
        if batch.candidates.len() > MAX_CANDIDATES_PER_PROMPT {
            return Err(LmTrainError::InvalidInput(format!(
                "prompt exceeds max {MAX_CANDIDATES_PER_PROMPT} candidates"
            )));
        }
        let exact_key = norm_prompt.to_ascii_lowercase();
        if !exact_prompts.insert(exact_key) {
            deduplicated_prompts += 1;
            continue;
        }
        let emb = match &batch.embedding {
            Some(v) if !v.is_empty() => {
                let mut copy = v.clone();
                normalize_l2(&mut copy);
                copy
            }
            _ => deterministic_text_embedding(norm_prompt),
        };
        let is_near_dup = kept_embeddings
            .iter()
            .any(|prev| f64::from(cosine_similarity(prev, &emb)) >= cfg.dedup_threshold);
        if is_near_dup {
            deduplicated_prompts += 1;
            continue;
        }
        kept_embeddings.push(emb);
        unique_batches.push(batch);
    }

    // Step 2: Score every candidate and bucket into SFT, DPO, and GRPO tracks.
    let mut total_candidates = 0usize;
    let mut passed_candidates = 0usize;
    let mut verified_sft: Vec<(String, String)> = Vec::new();
    let mut dpo_pairs: Vec<(String, String, String)> = Vec::new();
    let mut grpo_prompts: Vec<(String, String)> = Vec::new();

    for batch in unique_batches {
        if batch.candidates.is_empty() {
            continue;
        }
        let mut scored: Vec<(&str, f64)> = Vec::with_capacity(batch.candidates.len());
        let mut local_passed = 0usize;
        for cand in &batch.candidates {
            let text = cand.completion.trim();
            if text.is_empty() {
                continue;
            }
            total_candidates += 1;
            let s = match cand.score {
                Some(v) if v.is_finite() => v.clamp(0.0, 1.0),
                _ => verifier
                    .score(&batch.prompt, text, &batch.answer)?
                    .clamp(0.0, 1.0),
            };
            if s >= cfg.pass_threshold {
                passed_candidates += 1;
                local_passed += 1;
            }
            scored.push((text, s));
        }
        if scored.is_empty() {
            continue;
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let (best_text, best_score) = scored[0];
        let (worst_text, worst_score) = scored[scored.len() - 1];

        if best_score >= cfg.pass_threshold {
            verified_sft.push((batch.prompt.trim().to_owned(), best_text.to_owned()));
        }
        if best_score >= cfg.pass_threshold
            && best_score - worst_score >= cfg.dpo_min_margin
            && best_text != worst_text
        {
            dpo_pairs.push((
                batch.prompt.trim().to_owned(),
                best_text.to_owned(),
                worst_text.to_owned(),
            ));
        }
        let pass_rate = (local_passed as f64) / (scored.len() as f64);
        if pass_rate >= cfg.grpo_min_pass_rate && pass_rate <= cfg.grpo_max_pass_rate {
            let answer = if batch.answer.trim().is_empty() {
                best_text.to_owned()
            } else {
                batch.answer.trim().to_owned()
            };
            grpo_prompts.push((batch.prompt.trim().to_owned(), answer));
        }
    }

    // Step 3: Deterministic zero-leakage train/eval split of verified SFT rows.
    let mut indices: Vec<usize> = (0..verified_sft.len()).collect();
    let mut rng = SplitMix64::new(cfg.seed);
    for i in (1..indices.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        indices.swap(i, j);
    }
    let eval_count = if cfg.eval_fraction <= 0.0 || verified_sft.len() < 2 {
        0
    } else {
        ((verified_sft.len() as f64) * cfg.eval_fraction)
            .round()
            .clamp(1.0, (verified_sft.len() - 1) as f64) as usize
    };

    let mut eval_rows: Vec<&(String, String)> = Vec::with_capacity(eval_count);
    let mut eval_prompt_set: HashSet<&str> = HashSet::with_capacity(eval_count);
    let mut sft_rows: Vec<&(String, String)> =
        Vec::with_capacity(verified_sft.len().saturating_sub(eval_count));

    for (pos, &idx) in indices.iter().enumerate() {
        let pair = &verified_sft[idx];
        if pos < eval_count {
            eval_prompt_set.insert(pair.0.as_str());
            eval_rows.push(pair);
        } else if !eval_prompt_set.contains(pair.0.as_str()) {
            sft_rows.push(pair);
        }
    }

    // Enforce zero-leakage across ALL training tracks (SFT, DPO, and GRPO).
    let dpo_pairs: Vec<(String, String, String)> = dpo_pairs
        .into_iter()
        .filter(|(p, _, _)| !eval_prompt_set.contains(p.as_str()))
        .collect();
    let grpo_prompts: Vec<(String, String)> = grpo_prompts
        .into_iter()
        .filter(|(p, _)| !eval_prompt_set.contains(p.as_str()))
        .collect();

    // Step 4: Write all four artifacts + SHA-256 manifest.
    fs::create_dir_all(out_dir)?;
    let sft_path = out_dir.join("sft.jsonl");
    let eval_path = out_dir.join("eval.jsonl");
    let dpo_path = out_dir.join("dpo.jsonl");
    let grpo_path = out_dir.join("grpo.jsonl");
    let manifest_path = out_dir.join("manifest.json");

    let mut file_sha256 = HashMap::new();
    let sft_json: Vec<SftRow<'_>> = sft_rows
        .iter()
        .map(|(p, c)| SftRow {
            prompt: p,
            completion: c,
        })
        .collect();
    file_sha256.insert(
        "sft.jsonl".to_owned(),
        write_jsonl_rows_and_hash(&sft_path, &sft_json)?,
    );
    let eval_json: Vec<SftRow<'_>> = eval_rows
        .iter()
        .map(|(p, c)| SftRow {
            prompt: p,
            completion: c,
        })
        .collect();
    file_sha256.insert(
        "eval.jsonl".to_owned(),
        write_jsonl_rows_and_hash(&eval_path, &eval_json)?,
    );
    let dpo_json: Vec<DpoRow<'_>> = dpo_pairs
        .iter()
        .map(|(p, ch, rj)| DpoRow {
            prompt: p,
            chosen: ch,
            rejected: rj,
        })
        .collect();
    file_sha256.insert(
        "dpo.jsonl".to_owned(),
        write_jsonl_rows_and_hash(&dpo_path, &dpo_json)?,
    );
    let grpo_json: Vec<GrpoRow<'_>> = grpo_prompts
        .iter()
        .map(|(p, a)| GrpoRow {
            prompt: p,
            answer: a,
        })
        .collect();
    file_sha256.insert(
        "grpo.jsonl".to_owned(),
        write_jsonl_rows_and_hash(&grpo_path, &grpo_json)?,
    );

    let candidate_pass_rate = if total_candidates == 0 {
        0.0
    } else {
        (passed_candidates as f64) / (total_candidates as f64)
    };

    let report = SynthFactoryReport {
        input_prompts: batches.len(),
        total_candidates,
        deduplicated_prompts,
        candidate_pass_rate,
        sft_examples: sft_rows.len(),
        eval_examples: eval_rows.len(),
        dpo_pairs: dpo_pairs.len(),
        grpo_prompts: grpo_prompts.len(),
        sft_path: sft_path.display().to_string(),
        eval_path: eval_path.display().to_string(),
        dpo_path: dpo_path.display().to_string(),
        grpo_path: grpo_path.display().to_string(),
        manifest_path: manifest_path.display().to_string(),
        file_sha256,
    };

    let manifest_bytes = serde_json::to_vec_pretty(&report)?;
    fs::write(&manifest_path, &manifest_bytes)?;
    Ok(report)
}

#[allow(clippy::disallowed_methods)]
fn write_jsonl_rows_and_hash<R: Serialize>(path: &Path, items: &[R]) -> Result<String> {
    let mut buf = Vec::new();
    for row in items {
        serde_json::to_writer(&mut buf, row)?;
        buf.write_all(b"\n")?;
    }
    let sha = sha256_hex_bytes(&buf);
    fs::write(path, &buf)?;
    Ok(sha)
}

/// Loads a JSONL file of [`SynthPromptBatch`] records from disk.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on empty input or malformed JSON lines.
#[allow(clippy::disallowed_methods)]
pub fn load_synth_batches_jsonl(path: &Path) -> Result<Vec<SynthPromptBatch>> {
    let meta = fs::metadata(path)?;
    if !meta.is_file() || meta.len() > MAX_JSONL_FILE_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "input JSONL `{}` must be a regular file <= {MAX_JSONL_FILE_BYTES} bytes",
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
        let row: SynthPromptBatch = serde_json::from_str(trimmed).map_err(|e| {
            LmTrainError::InvalidInput(format!("line {} invalid SynthPromptBatch: {e}", idx + 1))
        })?;
        out.push(row);
    }
    if out.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "no SynthPromptBatch records found in `{}`",
            path.display()
        )));
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_synth_factory_dedup_schema_and_four_way_split() {
        let dir =
            std::env::temp_dir().join(format!("tensa_synth_factory_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let schema = serde_json::json!({
            "type": "object",
            "required": ["category", "priority"],
            "properties": {
                "category": { "type": "string" },
                "priority": { "type": "string" }
            }
        });

        let batches = vec![
            SynthPromptBatch {
                prompt: "Classify invoice double charge issue #101".to_owned(),
                answer: String::new(),
                candidates: vec![
                    SynthCandidate {
                        completion: r#"{"category":"billing","priority":"high"}"#.to_owned(),
                        score: None,
                    },
                    SynthCandidate {
                        completion: "not valid json at all".to_owned(),
                        score: None,
                    },
                ],
                embedding: None,
            },
            // Near-duplicate of prompt 1 -> must be dropped by semantic dedup.
            SynthPromptBatch {
                prompt: "Classify invoice double charge issue #102".to_owned(),
                answer: String::new(),
                candidates: vec![SynthCandidate {
                    completion: r#"{"category":"billing","priority":"high"}"#.to_owned(),
                    score: None,
                }],
                embedding: None,
            },
            SynthPromptBatch {
                prompt: "Safari browser returns HTTP 500 error during OAuth login".to_owned(),
                answer: String::new(),
                candidates: vec![
                    SynthCandidate {
                        completion: r#"{"category":"bug","priority":"high"}"#.to_owned(),
                        score: None,
                    },
                    SynthCandidate {
                        completion: r#"{"category":"bug"}"#.to_owned(),
                        score: None,
                    },
                ],
                embedding: None,
            },
            SynthPromptBatch {
                prompt: "Package box arrived crushed and wet at front porch".to_owned(),
                answer: String::new(),
                candidates: vec![SynthCandidate {
                    completion: r#"{"category":"shipping","priority":"high"}"#.to_owned(),
                    score: None,
                }],
                embedding: None,
            },
        ];

        let cfg = SynthFactoryConfig {
            inline_schema: Some(schema),
            dedup_threshold: 0.80,
            eval_fraction: 0.34,
            ..SynthFactoryConfig::default()
        };
        let rep = run_synth_factory(&batches, &dir, &cfg).expect("factory succeeds");
        assert_eq!(rep.deduplicated_prompts, 1);
        assert_eq!(rep.sft_examples + rep.eval_examples, 3);
        assert_eq!(rep.eval_examples, 1);
        // Eval prompts are strictly excluded from SFT, DPO, and GRPO tracks (zero leakage).
        let eval_raw = fs::read_to_string(&rep.eval_path).unwrap();
        let dpo_raw = fs::read_to_string(&rep.dpo_path).unwrap();
        let grpo_raw = fs::read_to_string(&rep.grpo_path).unwrap();
        let eval_prompt = serde_json::from_str::<Value>(eval_raw.lines().next().unwrap()).unwrap()
            ["prompt"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(
            !dpo_raw.contains(&eval_prompt),
            "eval prompt leaked into dpo.jsonl"
        );
        assert!(
            !grpo_raw.contains(&eval_prompt),
            "eval prompt leaked into grpo.jsonl"
        );
        assert!(rep.dpo_pairs >= 1);
        assert!(rep.grpo_prompts >= 1);
        assert!(Path::new(&rep.manifest_path).is_file());
        assert_eq!(rep.file_sha256.len(), 4);

        let _ = fs::remove_dir_all(&dir);
    }
}
