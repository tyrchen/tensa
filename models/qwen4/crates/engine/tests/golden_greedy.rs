//! Real-checkpoint greedy decode regression against a recorded golden token sequence.
//!
//! Replaces the former MLX side-by-side parity run: the golden sequence was recorded from this
//! engine on a known-good build, so any kernel or graph change that alters greedy output on the
//! real `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` checkpoint fails here.
//!
//! Each backend has its own fixture (`golden_greedy_oq4e_mtp_<backend>.json`): Metal and CUDA
//! round floating-point reductions differently, so their greedy paths agree on a prefix and may
//! then pick a different near-tied token.
//!
//! Ignored by default (needs the ~33 GB checkpoint and a GPU). Run with
//! `make golden-check MODEL_DIR=…` (`make cuda-golden-check` on the CUDA host); re-record after an
//! intentional numerical change with `make golden-record MODEL_DIR=… TOKENIZER_JSON=…`.
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "synchronous #[test] without an async runtime; fixture I/O and the checkpoint lock \
              file are one-shot local files"
)]

use std::{
    env, fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use tensa_qwen4::{
    core::DenseBits,
    engine::{DefaultBackend, Qwen4Model},
};
use tensa_qwen4_backend::Backend;
use tokenizers::Tokenizer;

const PROMPT: &str = "<|im_start|>user\nWrite a complete, idiomatic Rust implementation of a \
                      thread-safe LRU cache with O(1) get and put \
                      operations.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
const MAX_NEW_TOKENS: usize = 96;
/// Backend whose golden decode is the cross-backend reference.
const REFERENCE_BACKEND: &str = "Metal";
/// Minimum teacher-forced top-1 agreement with the reference backend's golden decode.
const MIN_CROSS_BACKEND_TOP1_AGREEMENT: f64 = 0.95;

/// Recorded golden decode.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GoldenGreedy {
    checkpoint: String,
    dense_bits: String,
    prompt: String,
    prompt_ids: Vec<u32>,
    max_new_tokens: usize,
    expected_ids: Vec<u32>,
}

fn fixture_path(backend: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "tests/fixtures/golden_greedy_oq4e_mtp_{}.json",
        backend.to_ascii_lowercase()
    ))
}

fn load_golden(backend: &str) -> Result<GoldenGreedy> {
    let path = fixture_path(backend);
    let json = fs::read_to_string(&path).with_context(|| format!("missing {}", path.display()))?;
    Ok(serde_json::from_str(&json)?)
}

fn load_model(model_dir: &Path) -> Result<Qwen4Model<DefaultBackend>> {
    Qwen4Model::<DefaultBackend>::from_dir(model_dir, DenseBits::Native)
        .with_context(|| format!("failed to load {}", model_dir.display()))
}

fn model_dir() -> Result<PathBuf> {
    env::var_os("QWEN4_MODEL_DIR")
        .map(PathBuf::from)
        .context("set QWEN4_MODEL_DIR to the Qwen4-35B-A3B-oQ4e-mtp snapshot directory")
}

fn decode(
    model: &Qwen4Model<DefaultBackend>,
    prompt_ids: &[u32],
    max_new_tokens: usize,
) -> Result<Vec<u32>> {
    let eos_ids = model.config().all_eos_token_ids();
    Ok(model
        .generate_greedy(prompt_ids, max_new_tokens, &eos_ids)?
        .token_ids)
}

/// Holds an exclusive cross-process lock while a real checkpoint is resident.
///
/// Each load maps ~33 GB of weights into unified memory; two concurrent loads (parallel test
/// threads, several terminals or agents) push a 64 GB Mac into sustained swapping until it stops
/// responding. Every real-checkpoint run in this file therefore loads the model once, inside this
/// lock.
fn real_model_lock() -> Result<fs::File> {
    let path = env::temp_dir().join("qwen4-rs-real-checkpoint.lock");
    let lock =
        fs::File::create(&path).with_context(|| format!("failed to open {}", path.display()))?;
    lock.lock()
        .with_context(|| format!("failed to lock {}", path.display()))?;
    Ok(lock)
}

fn record(model: &Qwen4Model<DefaultBackend>, model_dir: &Path) -> Result<()> {
    let tok_path = env::var_os("QWEN4_TOKENIZER_JSON")
        .map_or_else(|| model_dir.join("tokenizer.json"), PathBuf::from);
    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;
    let prompt_ids = tokenizer
        .encode(PROMPT, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let first = decode(model, &prompt_ids, MAX_NEW_TOKENS)?;
    let second = decode(model, &prompt_ids, MAX_NEW_TOKENS)?;
    ensure!(
        first == second,
        "greedy decode is not deterministic; refusing to record"
    );
    let golden = GoldenGreedy {
        checkpoint: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp".to_owned(),
        dense_bits: DenseBits::Native.to_string(),
        prompt: PROMPT.to_owned(),
        prompt_ids,
        max_new_tokens: MAX_NEW_TOKENS,
        expected_ids: first,
    };
    let path = fixture_path(DefaultBackend::NAME);
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).with_context(|| format!("failed to create {}", dir.display()))?;
    }
    fs::write(&path, serde_json::to_string_pretty(&golden)? + "\n")
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

/// This backend's greedy decode must reproduce its own recorded golden sequence token for token.
fn check_own_golden(model: &Qwen4Model<DefaultBackend>) -> Result<()> {
    let golden = load_golden(DefaultBackend::NAME)?;
    let got = decode(model, &golden.prompt_ids, golden.max_new_tokens)?;
    if got != golden.expected_ids {
        let first_diff = got
            .iter()
            .zip(&golden.expected_ids)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| got.len().min(golden.expected_ids.len()));
        bail!(
            "greedy decode diverged from golden at token {first_diff} (got {} tokens, expected {})",
            got.len(),
            golden.expected_ids.len()
        );
    }
    Ok(())
}

/// Teacher-forces the reference backend's golden decode through this backend: fed the reference
/// tokens one decode step at a time, this backend's greedy prediction must match the next
/// reference token at least [`MIN_CROSS_BACKEND_TOP1_AGREEMENT`] of the time. Exact sequences
/// differ across backends once a near-tied token flips; this bounds how often that happens.
fn check_reference_top1_agreement(model: &Qwen4Model<DefaultBackend>) -> Result<()> {
    let golden = load_golden(REFERENCE_BACKEND)?;
    let predictions = model.teacher_forced_greedy(&golden.prompt_ids, &golden.expected_ids)?;
    let mismatches: Vec<usize> = predictions
        .iter()
        .zip(&golden.expected_ids)
        .enumerate()
        .filter_map(|(pos, (got, want))| (got != want).then_some(pos))
        .collect();
    let total = golden.expected_ids.len();
    #[allow(clippy::cast_precision_loss)]
    let agreement = (total - mismatches.len()) as f64 / total.max(1) as f64;
    ensure!(
        agreement >= MIN_CROSS_BACKEND_TOP1_AGREEMENT,
        "{} top-1 agreement with {REFERENCE_BACKEND} is {agreement:.3} (< \
         {MIN_CROSS_BACKEND_TOP1_AGREEMENT}); mismatched positions {mismatches:?}",
        DefaultBackend::NAME,
    );
    Ok(())
}

/// The only real-checkpoint test in this crate: loads the model once under [`real_model_lock`]
/// and runs every check on it (or records this backend's fixture with `QWEN4_GOLDEN_RECORD`).
#[test]
#[ignore = "requires the real Qwen4-35B-A3B-oQ4e-mtp checkpoint and a GPU"]
fn test_should_reproduce_golden_decode_and_agree_with_reference_backend() -> Result<()> {
    let model_dir = model_dir()?;
    let _lock = real_model_lock()?;
    let model = load_model(&model_dir)?;
    if env::var_os("QWEN4_GOLDEN_RECORD").is_some() {
        return record(&model, &model_dir);
    }
    check_own_golden(&model)?;
    check_reference_top1_agreement(&model)
}
