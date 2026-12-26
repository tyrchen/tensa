//! Real-checkpoint golden parity & latency verification for `fishaudio/realtime1-mini-atd`
//! against official `examples/sample_speech.wav` + `examples/reference_chunks_preroll4.jsonl`
//! (`clade:RFC-134`). Works on both Apple Silicon (Metal) and NVIDIA GPUs (`--features cuda`).
//!
//! Run serially (`--test-threads=1`) in `--release`:
//! ```bash
//! # Metal
//! cargo test --release -p fish-atd --test golden_real_atd -- --ignored --nocapture --test-threads=1
//! # CUDA
//! cargo test --release -p fish-atd --features cuda --test golden_real_atd -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::print_stdout)]

use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

use serde::Deserialize;
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
use tensa_cuda::CudaContext as ActiveBackend;
use tensa_fish_realtime::{
    atd::{ALL_TURN_TOKENS, AtdSessionOptions, AtdStreamingSession, FishAtdModel},
    audio_encoder::{CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES},
};
#[cfg(target_os = "macos")]
use tensa_metal::MetalContext as ActiveBackend;

#[derive(Debug, Deserialize)]
struct RefChunk {
    chunk: usize,
    raw: String,
    aggregated: String,
    decoded: String,
    logits: BTreeMap<String, f32>,
    probs: BTreeMap<String, f32>,
    step_ms: f64,
}

fn resolve_atd_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("TENSA_FISH_ATD_DIR") {
        return PathBuf::from(p);
    }
    let home = std::env::var_os("HOME").unwrap_or_else(|| panic!("HOME not set"));
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--fishaudio--realtime1-mini-atd/snapshots");
    std::fs::read_dir(&snaps)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", snaps.display()))
        .flatten()
        .map(|e| e.path())
        .find(|p| p.join("config.json").is_file())
        .unwrap_or_else(|| panic!("no cached fishaudio/realtime1-mini-atd snapshot found"))
}

fn load_wav_16k_f32(path: &std::path::Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16_000, "expected 16 kHz WAV");
    assert_eq!(spec.channels, 1, "expected mono WAV");
    match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| f32::from(s.unwrap_or_else(|e| panic!("{e}"))) / 32_768.0)
            .collect(),
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.unwrap_or_else(|e| panic!("{e}")))
            .collect(),
    }
}

#[test]
#[ignore = "loads real ~9.7 GB fishaudio/realtime1-mini-atd weights; run with --test-threads=1"]
fn test_should_match_official_atd_reference_chunks_on_gpu() {
    let model_dir = resolve_atd_dir();
    println!("Loading ATD from {}", model_dir.display());
    let t_load = std::time::Instant::now();
    #[cfg(target_os = "macos")]
    let dev = Arc::new(ActiveBackend::new().unwrap_or_else(|e| panic!("metal init: {e}")));
    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    let dev = Arc::new(ActiveBackend::with_ordinal(0).unwrap_or_else(|e| panic!("cuda init: {e}")));
    let model = Arc::new(
        FishAtdModel::load(dev, &model_dir).unwrap_or_else(|e| panic!("FishAtdModel::load: {e}")),
    );
    println!(
        "Loaded ATD ({:.2} GiB) in {:.2}s",
        (model.memory_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
        t_load.elapsed().as_secs_f64()
    );

    let wav = load_wav_16k_f32(&model_dir.join("examples/sample_speech.wav"));
    let ref_text =
        std::fs::read_to_string(model_dir.join("examples/reference_chunks_preroll4.jsonl"))
            .unwrap_or_else(|e| panic!("read ref jsonl: {e}"));
    let refs: Vec<RefChunk> = ref_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("parse ref line: {e}")))
        .collect();
    println!(
        "Loaded {} reference chunks ({} wav samples)",
        refs.len(),
        wav.len()
    );

    let mut session = AtdStreamingSession::new(model, AtdSessionOptions::default())
        .unwrap_or_else(|e| panic!("session init: {e}"));

    let mut cursor = 0_usize;
    let mut raw_matches = 0_usize;
    let mut decoded_matches = 0_usize;
    let mut max_logit_diff = 0.0_f32;
    let mut max_prob_diff = 0.0_f32;
    let mut step_times = Vec::with_capacity(refs.len());

    for ref_c in &refs {
        let take = if ref_c.chunk == 0 {
            CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES
        } else {
            CHUNK_SAMPLES
        };
        let end = (cursor + take).min(wav.len());
        let mut slice = wav[cursor..end].to_vec();
        if slice.len() < take {
            slice.resize(take, 0.0);
        }
        cursor = end;

        let res = session
            .step(&slice, false)
            .unwrap_or_else(|e| panic!("chunk {} failed: {e}", ref_c.chunk));
        step_times.push(res.step_ms);

        let mut chunk_max_ldiff = 0.0_f32;
        for tok in ALL_TURN_TOKENS {
            let r_logit = ref_c.logits[tok.as_str()];
            let r_prob = ref_c.probs[tok.as_str()];
            let ldiff = (res.logits[tok.index()] - r_logit).abs();
            let pdiff = (res.probs[tok.index()] - r_prob).abs();
            chunk_max_ldiff = chunk_max_ldiff.max(ldiff);
            max_logit_diff = max_logit_diff.max(ldiff);
            max_prob_diff = max_prob_diff.max(pdiff);
        }

        let raw_ok = res.raw_token.as_str() == ref_c.raw;
        let agg_ok = res.aggregated_token.as_str() == ref_c.aggregated;
        let dec_ok = res.decoded_token.as_str() == ref_c.decoded;
        assert!(
            agg_ok,
            "chunk {} aggregated mismatch: {} vs {}",
            ref_c.chunk, res.aggregated_token, ref_c.aggregated
        );
        if raw_ok {
            raw_matches += 1;
        }
        if dec_ok {
            decoded_matches += 1;
        }
        println!(
            "chunk {:2} | raw {:28} (ref {:28}) | dec {:28} (ref {:28}) | max|dlogit|={:.3} | \
             {:.2} ms (ref {:.2} ms)",
            ref_c.chunk,
            res.raw_token.as_str(),
            ref_c.raw,
            res.decoded_token.as_str(),
            ref_c.decoded,
            chunk_max_ldiff,
            res.step_ms,
            ref_c.step_ms,
        );
    }

    let warm_steps = if step_times.len() > 2 {
        &step_times[2..]
    } else {
        &step_times[..]
    };
    let warm_mean_ms = warm_steps.iter().sum::<f64>() / warm_steps.len().max(1) as f64;
    let mut sorted = step_times.clone();
    sorted.sort_by(f64::total_cmp);
    let median_ms = sorted[sorted.len() / 2];
    println!(
        "\nSUMMARY: raw_match={}/{} decoded_match={}/{} max_logit_diff={:.4} max_prob_diff={:.5} \
         median_step_ms={:.2} ms warm_mean_ms={:.2} ms ({:.2}x RT)",
        raw_matches,
        refs.len(),
        decoded_matches,
        refs.len(),
        max_logit_diff,
        max_prob_diff,
        median_ms,
        warm_mean_ms,
        320.0 / warm_mean_ms.max(1e-6),
    );

    assert_eq!(
        raw_matches,
        refs.len(),
        "all raw turn tokens must match official reference"
    );
    assert_eq!(
        decoded_matches,
        refs.len(),
        "all decoded turn tokens must match official reference"
    );
}
