//! Phase M3 (`clade:DES-398`) Lightning MTP + Stochastic Sampler +
//! Long-Context QSA Sparse Indexer benchmark shootout on real `Qwen4-35B-A3B-oQ4e-mtp`.

use std::{path::PathBuf, time::Instant};

use anyhow::{Context, Result, bail};
use tensa_qwen4::{
    core::{DenseBits, LmHeadBits, PleBits, VocabFilter},
    engine::{DefaultBackend, ModelLoadOptions, Qwen4Model, SamplingConfig},
};
use tensa_qwen4_backend::Backend;
use tokenizers::Tokenizer;

const PROMPT_ZH: &str = "<|im_start|>user\n请用简明清晰的中文解释 Rust \
                         的所有权（Ownership）和借用检查器（Borrow \
                         Checker）的核心规则，并给出一个简短代码示例。<|im_end|>\\
                         n<|im_start|>assistant\n<think>\n\n</think>\n";

const PROMPT_LRU: &str = "<|im_start|>user\nWrite a complete, idiomatic Rust implementation of a \
                          thread-safe LRU cache with O(1) get and put operations, including unit \
                          tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";

const PROMPT_REFACTOR: &str =
    "<|im_start|>user\nRefactor this Rust code to add `#[derive(Debug, Clone, PartialEq)]`, doc \
     comments on every field and method, and a `validate(&self) -> Result<(), String>` method, \
     preserving every field name and type verbatim:\n```rust\npub struct InferenceConfig {\npub \
     listen_addr: String,\npub model_dir: String,\npub wired_limit_gib: usize,\npub mtp_enabled: \
     bool,\npub mtp_draft_depth: usize,\npub max_context_tokens: usize,\npub max_concurrency: \
     usize,\npub request_timeout_secs: u64,\n}\nimpl InferenceConfig {\npub fn default_local() -> \
     Self {\nSelf {\nlisten_addr: \"127.0.0.1:8080\".into(),\nmodel_dir: \
     \"./models/qwen4\".into(),\nwired_limit_gib: 48,\nmtp_enabled: true,\nmtp_draft_depth: \
     2,\nmax_context_tokens: 131072,\nmax_concurrency: 8,\nrequest_timeout_secs: \
     1800,\n}\n}\n}\n```\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";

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
        bail!("usage: m3_mtp_shootout <model_dir> <tokenizer_json> [native|6|4] [k=2]");
    };
    let model_dir = PathBuf::from(model_dir_str);
    let tok_path = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("tokenizer.json"));
    let dense_bits: DenseBits = args
        .get(3)
        .map_or(Ok(DenseBits::Bits4), |s| s.parse())
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let k: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2);
    let long_paras: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(180);
    let vocab_filter: VocabFilter = std::env::var("QWEN4_VOCAB_FILTER")
        .ok()
        .map_or(Ok(VocabFilter::All), |s| s.parse())
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let lm_head_bits: LmHeadBits = std::env::var("QWEN4_LM_HEAD_BITS")
        .ok()
        .map_or(Ok(LmHeadBits::Native), |s| s.parse())
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let ple_bits: PleBits = std::env::var("QWEN4_PLE_BITS")
        .ok()
        .map_or(Ok(PleBits::Native), |s| s.parse())
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let ple_resident: bool = std::env::var("QWEN4_PLE_RESIDENT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(true);

    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;
    let encode = |text: &str| -> Result<Vec<u32>> {
        Ok(tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    };

    let t_load = Instant::now();
    let load_opts = ModelLoadOptions {
        dense_bits,
        vocab_filter,
        lm_head_bits,
        ple_bits,
        ple_resident,
        tokenizer_path: Some(tok_path.clone()),
        include_mtp: true,
        ..ModelLoadOptions::default()
    };
    let model = Qwen4Model::<DefaultBackend>::from_dir_with_load_options(&model_dir, &load_opts)
        .with_context(|| format!("failed to load the model from {}", model_dir.display()))?;
    let load_secs = t_load.elapsed().as_secs_f64();
    let eos_ids = model.config().all_eos_token_ids();

    println!("\n================================================================================");
    println!(
        " {} Shootout | dense={dense_bits} | vocab={vocab_filter} ({}) | lm_head={}b | \
         ple={ple_bits} (res={ple_resident}) | K={k} | load={load_secs:.2}s | wired={} MiB",
        DefaultBackend::NAME,
        model.active_vocab(),
        model.lm_head_bits(),
        model.wired_bytes() / (1024 * 1024),
    );
    println!("================================================================================");

    // Warmup
    let lru_ids = encode(PROMPT_LRU)?;
    let _ = model.generate_mtp(&lru_ids, 12, &eos_ids, k, SamplingConfig::default())?;

    // 1. Greedy Parity Check (MTP K vs Non-MTP K=0 on first 64 tokens!)
    let base64 = model.generate_greedy(&lru_ids, 64, &eos_ids)?;
    let mtp64 = model.generate_mtp(&lru_ids, 64, &eos_ids, k, SamplingConfig::default())?;
    let exact_match = base64.token_ids == mtp64.token_ids;
    let first_diff = base64
        .token_ids
        .iter()
        .zip(mtp64.token_ids.iter())
        .position(|(a, b)| a != b);
    println!(
        " [Parity 64t] exact_match={exact_match} first_diff={first_diff:?} | base={:.1} tok/s vs \
         MTP={:.1} tok/s (accept={:.2} tok/cyc, {:.1}%)",
        base64.decode_tok_per_sec(),
        mtp64.decode_tok_per_sec(),
        mtp64.mean_tokens_per_cycle(),
        mtp64.acceptance_rate() * 100.0
    );

    // 2. LRU Cache 256 tokens (Greedy, MTP K)
    let r_lru = model.generate_mtp(&lru_ids, 256, &eos_ids, k, SamplingConfig::default())?;
    let txt_lru = tokenizer
        .decode(&r_lru.token_ids, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    println!(
        " [LRU 256t Greedy K={k}] {:.1} tok/s | TTFT={:.1} ms | accept={:.2} tok/cyc ({:.1}%) | \
         lookup={} | enc={:.0} us",
        r_lru.decode_tok_per_sec(),
        r_lru.ttft_secs * 1e3,
        r_lru.mean_tokens_per_cycle(),
        r_lru.acceptance_rate() * 100.0,
        r_lru.prompt_lookup_cycles,
        r_lru.mean_encode_us,
    );

    // 3. Rust Struct Refactor 384 tokens (Greedy, MTP K + Prompt Lookup)
    let ref_ids = encode(PROMPT_REFACTOR)?;
    let r_ref = model.generate_mtp(&ref_ids, 384, &eos_ids, k, SamplingConfig::default())?;
    println!(
        " [Refactor 384t Greedy K={k}] {:.1} tok/s | TTFT={:.1} ms | accept={:.2} tok/cyc \
         ({:.1}%) | lookup={} | enc={:.0} us",
        r_ref.decode_tok_per_sec(),
        r_ref.ttft_secs * 1e3,
        r_ref.mean_tokens_per_cycle(),
        r_ref.acceptance_rate() * 100.0,
        r_ref.prompt_lookup_cycles,
        r_ref.mean_encode_us,
    );

    // 4. Stochastic Sampling (temp=0.6, top_p=0.95) 256 tokens
    let stoch_cfg = SamplingConfig {
        temperature: 0.6,
        top_p: 0.95,
        seed: 2026,
        ..SamplingConfig::default()
    };
    let r_st = model.generate_mtp(&lru_ids, 256, &eos_ids, k, stoch_cfg)?;
    println!(
        " [LRU 256t Stoch t=0.6 p=0.95 K={k}] {:.1} tok/s | TTFT={:.1} ms | accept={:.2} tok/cyc \
         ({:.1}%) | enc={:.0} us",
        r_st.decode_tok_per_sec(),
        r_st.ttft_secs * 1e3,
        r_st.mean_tokens_per_cycle(),
        r_st.acceptance_rate() * 100.0,
        r_st.mean_encode_us,
    );

    // 4a. Sampled matrix: three prompts x three sampler presets x two seeds, K vs K=0
    //     (skippable with `QWEN4_FAST_SHOOTOUT=1` for rapid A/B profiling).
    let fast_mode = std::env::var("QWEN4_FAST_SHOOTOUT")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if !fast_mode {
        let sampled_prompts = [
            ("LRU", encode(PROMPT_LRU)?),
            ("Refactor", encode(PROMPT_REFACTOR)?),
            ("ZH-Rust", encode(PROMPT_ZH)?),
        ];
        let presets = [
            ("t=0.6 p=0.95", 0.6_f32, 0.95_f32, 0_u32),
            ("t=0.7 p=0.8 k=20", 0.7, 0.8, 20),
            ("t=1.0", 1.0, 1.0, 0),
        ];
        for (name, ids) in &sampled_prompts {
            for (label, temperature, top_p, top_k) in presets {
                let mut base_tps = 0.0_f64;
                let mut mtp_tps = 0.0_f64;
                let mut per_cycle = 0.0_f64;
                let mut accept = 0.0_f64;
                let mut lookups = 0_usize;
                let seeds = [2026_u64, 7];
                for seed in seeds {
                    let cfg = SamplingConfig {
                        temperature,
                        top_p,
                        top_k,
                        seed,
                        ..SamplingConfig::default()
                    };
                    let base = model.generate_mtp(ids, 256, &eos_ids, 0, cfg)?;
                    let r = model.generate_mtp(ids, 256, &eos_ids, k, cfg)?;
                    base_tps += base.decode_tok_per_sec();
                    mtp_tps += r.decode_tok_per_sec();
                    per_cycle += r.mean_tokens_per_cycle();
                    accept += r.acceptance_rate();
                    lookups += r.prompt_lookup_cycles;
                }
                #[allow(clippy::cast_precision_loss)]
                let n = seeds.len() as f64;
                println!(
                    " [Sampled {name} 256t {label} K={k}] {:.1} tok/s vs K=0 {:.1} tok/s ({:.2}x) \
                     | accept={:.2} tok/cyc ({:.1}%) | lookup={lookups}",
                    mtp_tps / n,
                    base_tps / n,
                    mtp_tps / base_tps.max(1e-9),
                    per_cycle / n,
                    accept / n * 100.0,
                );
            }
        }
    }

    // 4b. Chinese Rust Explanation 256 tokens (Greedy, MTP K) — validates EN+ZH vocab filter & PLE!
    let zh_ids = encode(PROMPT_ZH)?;
    let r_zh = model.generate_mtp(&zh_ids, 256, &eos_ids, k, SamplingConfig::default())?;
    let txt_zh = tokenizer
        .decode(&r_zh.token_ids, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    println!(
        " [ZH-Rust 256t Greedy K={k}] {:.1} tok/s | TTFT={:.1} ms | accept={:.2} tok/cyc ({:.1}%) \
         | preview={}",
        r_zh.decode_tok_per_sec(),
        r_zh.ttft_secs * 1e3,
        r_zh.mean_tokens_per_cycle(),
        r_zh.acceptance_rate() * 100.0,
        txt_zh
            .chars()
            .take(72)
            .collect::<String>()
            .replace('\n', " "),
    );

    // 4c. V5-P1 Exact Penalty + DFlash2 / MTP Tree Verification (presence_penalty=0.6, rep=1.05).
    let pen_sampling = SamplingConfig {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        repetition_penalty: 1.05,
        presence_penalty: 0.6,
        frequency_penalty: 0.1,
        seed: 2026,
        ..SamplingConfig::default()
    };
    let r_pen = model.generate_mtp(&zh_ids, 256, &eos_ids, k, pen_sampling)?;
    println!(
        " [V5-P1 Penalty ZH-Rust 256t K={k}] {:.1} tok/s | TTFT={:.1} ms | accept={:.2} tok/cyc \
         ({:.1}%)",
        r_pen.decode_tok_per_sec(),
        r_pen.ttft_secs * 1e3,
        r_pen.mean_tokens_per_cycle(),
        r_pen.acceptance_rate() * 100.0,
    );

    // 5. Long-Context QSA Sparse Indexer (> 2048 tokens!)
    let mut long_text =
        String::from("<|im_start|>user\nRemember this exact secret codename: TITAN-M5-4096.\n\n");
    for i in 0..long_paras {
        long_text.push_str(&format!(
            "Paragraph {i}: Apple Silicon unified memory architecture enables zero-copy Metal 4 \
             tensor execution across 40 hybrid Gated DeltaNet and QSA sparse attention layers.\n"
        ));
    }
    long_text.push_str(
        "\nWhat was the exact secret codename at the top of my message? Reply in one \
         sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    );
    let long_ids = encode(&long_text)?;
    let r_long = model.generate_mtp(&long_ids, 64, &eos_ids, k, SamplingConfig::default())?;
    let txt_long = tokenizer
        .decode(&r_long.token_ids, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let recalled = txt_long.contains("TITAN-M5-4096");
    println!(
        " [LongCtx {}t QSA-Sparse K={k}] {:.1} tok/s | TTFT={:.1} ms | accept={:.2} | \
         needle_recalled={recalled} -> {}",
        long_ids.len(),
        r_long.decode_tok_per_sec(),
        r_long.ttft_secs * 1e3,
        r_long.mean_tokens_per_cycle(),
        txt_long.trim().replace('\n', " "),
    );

    if let Some(ec) = model.expert_cache_stats() {
        let tot = ec.hits + ec.misses;
        let hit_pct = if tot > 0 {
            (ec.hits as f64) * 100.0 / (tot as f64)
        } else {
            0.0
        };
        println!(
            " [ExpertCache SLRU] slabs={} ({} MiB) | resident={}/{} experts | hits={} misses={} \
             ({hit_pct:.1}% hit, prefetch_hits={}) | evictions={} | pread={:.1} MiB",
            ec.slabs_allocated,
            ec.total_slab_bytes / (1024 * 1024),
            ec.resident_experts,
            ec.capacity_experts,
            ec.hits,
            ec.misses,
            ec.prefetch_hits,
            ec.evictions,
            (ec.bytes_read as f64) / (1024.0 * 1024.0),
        );
    }

    println!("--------------------------------------------------------------------------------");
    println!(
        "LRU Preview:\n{}",
        txt_lru.chars().take(280).collect::<String>()
    );
    println!("================================================================================\n");
    Ok(())
}
