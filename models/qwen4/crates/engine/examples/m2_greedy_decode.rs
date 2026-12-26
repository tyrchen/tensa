//! Phase M2 (`clade:DES-398`) real 35B `Qwen4-35B-A3B-oQ4e-mtp` greedy decode speed profile:
//! load time, TTFT, decode tok/s, host encode cost, output preview, and the per-component GPU
//! breakdown of one `S=1` decode step. Token-exact regression lives in `tests/golden_greedy.rs`.

use std::{path::PathBuf, time::Instant};

use anyhow::{Context, Result, bail};
use tensa_qwen4::{
    core::DenseBits,
    engine::{DefaultBackend, Qwen4Model},
};
use tensa_qwen4_backend::Backend;
use tokenizers::Tokenizer;

const DEFAULT_PROMPT: &str = "<|im_start|>user\nWrite a complete, idiomatic Rust implementation \
                              of a thread-safe LRU cache with O(1) get and put operations, \
                              including unit \
                              tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";

#[allow(clippy::print_stdout)]
fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        .compact()
        .init();

    let args: Vec<String> = std::env::args().collect();
    let Some(model_dir_str) = args.get(1) else {
        bail!("usage: m2_greedy_decode <model_dir> <tokenizer_json> [native|6|4] [max_tokens=256]");
    };
    let model_dir = PathBuf::from(model_dir_str);
    let tok_path = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("tokenizer.json"));
    let dense_bits: DenseBits = args
        .get(3)
        .map_or(Ok(DenseBits::Native), |s| s.parse())
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let max_tokens: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(256);

    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;
    let prompt_ids = tokenizer
        .encode(DEFAULT_PROMPT, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();

    let t_load = Instant::now();
    let model = Qwen4Model::<DefaultBackend>::from_dir(&model_dir, dense_bits)
        .with_context(|| format!("failed to load the model from {}", model_dir.display()))?;
    let load_secs = t_load.elapsed().as_secs_f64();
    let eos_ids = model.config().all_eos_token_ids();

    // Warmup 8 tokens
    let _ = model.generate_greedy(&prompt_ids, 8, &eos_ids)?;

    // Measured run
    let rep = model.generate_greedy(&prompt_ids, max_tokens, &eos_ids)?;
    let decoded = tokenizer
        .decode(&rep.token_ids, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("\n========================================================================");
    println!(
        " {} | dense_bits={dense_bits} | load={load_secs:.2}s",
        DefaultBackend::NAME
    );
    println!("========================================================================");
    println!(
        " Prompt={} tok | Gen={} tok | TTFT={:.1} ms",
        rep.prompt_tokens,
        rep.token_ids.len(),
        rep.ttft_secs * 1e3
    );
    println!(
        " Decode: {:.1} tok/s ({:.2} ms/tok) | Host CPU encode: {:.1} us/step!",
        rep.decode_tok_per_sec(),
        1000.0 / rep.decode_tok_per_sec().max(1e-6),
        rep.mean_encode_us
    );
    println!("------------------------------------------------------------------------");
    println!(
        "Preview:\n{}",
        decoded.chars().take(480).collect::<String>()
    );
    println!("------------------------------------------------------------------------");
    println!("GPU Component Breakdown (S=1 decode):");
    for (name, ms) in model.profile_decode_breakdown()? {
        println!("  {name:<18} : {ms:6.2} ms");
    }
    println!("========================================================================\n");
    Ok(())
}
