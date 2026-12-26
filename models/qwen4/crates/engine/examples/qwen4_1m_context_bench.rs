//! Real-hardware 128K / 256K / 512K / 1M long-context incremental benchmark & verification for
//! Qwen4 `PagedQ4Nvme` + Persistent NVMe KV Snapshots.
//!
//! Runs ONE continuous 1,048,576-token (`1M`) GPU `ModelCache` (`hot_tokens = 16,384`, `< 500 MiB`
//! RAM + VRAM) across four progressive checkpoints (`128K`, `256K`, `512K`, `1M`), measuring at
//! every checkpoint:
//! - Incremental & cumulative prefill latency and throughput (`tok/s`)
//! - Resident KV GPU/RAM footprint (`MiB`) & NVMe cold spill footprint (`MiB` / `GiB`)
//! - O(1) CoW fork latency (`ms`), sustained decode throughput (`tok/s`, MTP `K=2`), and
//!   Needle-in-a-Haystack recall (both the earliest cold needle at ~2K tokens and the tier's latest
//!   needle)
//! - Persistent NVMe KV snapshot `save_cache_snapshot` latency & disk size (with APFS/reflink
//!   zero-copy clone), followed by cold `load_cache_snapshot` latency (`ms`), 0-overlay
//!   verification, and Needle-in-a-Haystack recall from the reloaded read-only CoW snapshot (0
//!   re-prefill!).
//!
//! Usage:
//!   cargo run --release -p qwen4-rs-engine --example qwen4_1m_context_bench -- \
//!     <model_dir> <tokenizer_json> [--json-out <path>] [--max-tier 128k|256k|512k|1m]
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::disallowed_methods)]

use std::{
    fs,
    ops::ControlFlow,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use serde::Serialize;
use tensa_qwen4::engine::{
    DefaultBackend, LayerCache, ModelCache, ModelLoadOptions, PAGE_TOKENS, PagedKvConfig,
    QsaKvMode, Qwen4Model, SamplingConfig,
};
use tensa_qwen4_backend::Backend;
use tokenizers::Tokenizer;

const MAX_CTX_1M: u32 = 1_048_576;
const HOT_PAGES_16K: u32 = 256; // 256 * 64 = 16,384 hot tokens -> ~444 MiB total KV RAM+VRAM.
const PROGRESS_STEP_TOKENS: usize = 16_384;

#[derive(Debug, Clone)]
struct NeedleSpec {
    label: &'static str,
    target_token_pos: usize,
    record_text: &'static str,
    question: &'static str,
    expected_code: &'static str,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct NeedleCheckResult {
    label: String,
    needle_token_pos: usize,
    distance_tokens: usize,
    expected: String,
    output: String,
    matched: bool,
    latency_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct TierReport {
    tier: String,
    target_tokens: usize,
    actual_tokens: usize,
    incremental_tokens: usize,
    incremental_prefill_secs: f64,
    incremental_prefill_tok_s: f64,
    cumulative_prefill_secs: f64,
    cumulative_prefill_tok_s: f64,
    kv_memory_mib: f64,
    spilled_cold_slots: u64,
    nvme_spill_mib: f64,
    cow_fork_ms: f64,
    decode_tokens: usize,
    decode_secs: f64,
    decode_tok_s: f64,
    live_needle_checks: Vec<NeedleCheckResult>,
    snapshot_save_ms: f64,
    snapshot_state_bin_mib: f64,
    snapshot_spill_mib: f64,
    snapshot_total_disk_mib: f64,
    snapshot_cold_load_ms: f64,
    snapshot_speedup_vs_prefill: f64,
    snapshot_overlay_files_on_load: usize,
    reloaded_needle_check: NeedleCheckResult,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct FullBenchReport {
    backend: String,
    model_dir: String,
    load_secs: f64,
    max_ctx: u32,
    hot_tokens: u32,
    tiers: Vec<TierReport>,
}

fn build_filler_block(block_idx: usize) -> String {
    const SUBSYSTEMS: [&str; 8] = [
        "orbital-relay",
        "cryo-manifold",
        "gyro-stabilizer",
        "solar-array-bus",
        "star-tracker",
        "ion-thruster-grid",
        "thermal-radiator",
        "deep-space-transponder",
    ];
    const SECTORS: [&str; 6] = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"];
    let sub = SUBSYSTEMS[block_idx % SUBSYSTEMS.len()];
    let sec = SECTORS[(block_idx / 3) % SECTORS.len()];
    let voltage = 27.1 + ((block_idx * 17) % 19) as f64 * 0.1;
    let temp_c = -18.5 + ((block_idx * 29) % 45) as f64 * 0.5;
    let rpm = 1420 + (block_idx * 37) % 580;
    format!(
        "[LOG-{block_idx:06}] Sector {sec} subsystem {sub} nominal check: bus voltage \
         {voltage:.1}V, radiator plate {temp_c:.1}C, wheel speed {rpm} rpm, packet CRC verified, \
         telemetry frame archived for mission audit.\n"
    )
}

type NeedlePositions = Vec<(String, usize)>;

fn build_corpus_tokens(
    tokenizer: &Tokenizer,
    target_total_tokens: usize,
    needles: &[NeedleSpec],
) -> Result<(Vec<u32>, NeedlePositions)> {
    let header = "<|im_start|>user\nYou are reading a long spacecraft mission telemetry archive. \
                  Hidden inside the archive are several IMPORTANT ARCHIVE RECORD lines with exact \
                  authorization passcodes. Answer the question at the very end using only the \
                  exact passcode from the archive.\n\n";
    let mut tokens = tokenizer
        .encode(header, false)
        .map_err(|e| anyhow::anyhow!("encode header failed: {e}"))?
        .get_ids()
        .to_vec();

    let mut next_needle = 0usize;
    let mut actual_needle_positions = Vec::with_capacity(needles.len());
    let mut block_idx = 0usize;

    // Encode filler blocks in batches of 32 lines for fast tokenization (~200K tok/s on CPU).
    while tokens.len() < target_total_tokens {
        if next_needle < needles.len() && tokens.len() >= needles[next_needle].target_token_pos {
            let n = &needles[next_needle];
            let pos = tokens.len();
            let n_ids = tokenizer
                .encode(n.record_text, false)
                .map_err(|e| anyhow::anyhow!("encode needle failed: {e}"))?
                .get_ids()
                .to_vec();
            tokens.extend_from_slice(&n_ids);
            actual_needle_positions.push((n.label.to_owned(), pos));
            next_needle += 1;
            continue;
        }

        let next_stop = if next_needle < needles.len() {
            needles[next_needle]
                .target_token_pos
                .min(target_total_tokens)
        } else {
            target_total_tokens
        };
        let remaining = next_stop.saturating_sub(tokens.len());
        let batch_lines = (remaining / 42).clamp(1, 64);
        let mut chunk = String::with_capacity(batch_lines * 180);
        for _ in 0..batch_lines {
            chunk.push_str(&build_filler_block(block_idx));
            block_idx += 1;
        }
        let ids = tokenizer
            .encode(chunk, false)
            .map_err(|e| anyhow::anyhow!("encode filler failed: {e}"))?
            .get_ids()
            .to_vec();
        let take = ids.len().min(target_total_tokens - tokens.len());
        tokens.extend_from_slice(&ids[..take]);
    }
    tokens.truncate(target_total_tokens);
    Ok((tokens, actual_needle_positions))
}

fn spilled_slots_count(cache: &ModelCache<DefaultBackend>) -> u64 {
    cache
        .layers
        .iter()
        .find_map(|l| match l {
            LayerCache::QsaPagedQ4 {
                cold_store: Some(cs),
                ..
            } => Some(cs.allocated_slots()),
            _ => None,
        })
        .unwrap_or(0)
}

fn run_needle_query(
    model: &Qwen4Model<DefaultBackend>,
    tokenizer: &Tokenizer,
    eos_ids: &[u32],
    cache: &mut ModelCache<DefaultBackend>,
    needle: &NeedleSpec,
    needle_token_pos: usize,
    ctx_tokens: usize,
) -> Result<NeedleCheckResult> {
    let prompt = format!(
        "\n\nQuestion: {}\nReply with ONLY the exact \
         code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
        needle.question
    );
    let q_ids = tokenizer
        .encode(prompt, false)
        .map_err(|e| anyhow::anyhow!("encode query failed: {e}"))?
        .get_ids()
        .to_vec();

    let mut out_toks = Vec::new();
    let t0 = Instant::now();
    let _ = model.generate_streaming_with_cache(
        cache,
        &q_ids,
        24,
        eos_ids,
        2,
        SamplingConfig::default(),
        None,
        |t| {
            out_toks.push(t);
            ControlFlow::Continue(())
        },
    )?;
    let latency_ms = t0.elapsed().as_secs_f64() * 1e3;
    let out_text = tokenizer
        .decode(&out_toks, true)
        .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?
        .trim()
        .replace('\n', " ");
    let matched = out_text.contains(needle.expected_code);
    Ok(NeedleCheckResult {
        label: needle.label.to_owned(),
        needle_token_pos,
        distance_tokens: ctx_tokens.saturating_sub(needle_token_pos),
        expected: needle.expected_code.to_owned(),
        output: out_text,
        matched,
        latency_ms,
    })
}

fn run_decode_bench(
    model: &Qwen4Model<DefaultBackend>,
    tokenizer: &Tokenizer,
    eos_ids: &[u32],
    cache: &mut ModelCache<DefaultBackend>,
) -> Result<(usize, f64, f64)> {
    let prompt = "\n\nQuestion: Summarize in three detailed technical sentences the general \
                  telemetry checks performed across the \
                  archive.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
    let q_ids = tokenizer
        .encode(prompt, false)
        .map_err(|e| anyhow::anyhow!("encode decode prompt failed: {e}"))?
        .get_ids()
        .to_vec();

    let mut toks = Vec::new();
    let stats = model.generate_streaming_with_cache(
        cache,
        &q_ids,
        64,
        eos_ids,
        2,
        SamplingConfig::default(),
        None,
        |t| {
            toks.push(t);
            ControlFlow::Continue(())
        },
    )?;
    let decode_secs = stats.decode_secs.max(1e-6);
    let tok_s = (toks.len() as f64) / decode_secs;
    Ok((toks.len(), decode_secs, tok_s))
}

fn count_files_in_dir(dir: &Path) -> usize {
    fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .count()
}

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
    if args.len() < 3 {
        bail!(
            "usage: qwen4_1m_context_bench <model_dir> <tokenizer_json> [--json-out <path>] \
             [--max-tier 128k|256k|512k|1m]"
        );
    }
    let model_dir = PathBuf::from(&args[1]);
    let tok_path = PathBuf::from(&args[2]);
    let mut json_out: Option<PathBuf> = None;
    let mut max_tier_idx: usize = 3;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--json-out" if i + 1 < args.len() => {
                json_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--max-tier" if i + 1 < args.len() => {
                max_tier_idx = match args[i + 1].to_ascii_lowercase().as_str() {
                    "128k" => 0,
                    "256k" => 1,
                    "512k" => 2,
                    "1m" => 3,
                    other => bail!("unknown --max-tier `{other}` (use 128k|256k|512k|1m)"),
                };
                i += 2;
            }
            other => bail!("unexpected argument `{other}`"),
        }
    }

    let all_tiers: [(&str, usize, usize); 4] = [
        ("128K", 131_072, 1),
        ("256K", 262_144, 2),
        ("512K", 524_288, 3),
        ("1M", 1_048_000, 4), /* Leaves 576 tokens headroom inside 1,048,576 for CoW query +
                               * decode. */
    ];
    let active_tiers = &all_tiers[..=max_tier_idx];
    let final_tokens = active_tiers.last().map_or(131_072, |t| t.1);

    let needles = [
        NeedleSpec {
            label: "early-2K",
            target_token_pos: 2_048,
            record_text: "\nIMPORTANT ARCHIVE RECORD [ALPHA-0]: The primary launch authorization \
                          code is ORION-7492-SIGMA.\n",
            question: "What is the primary launch authorization code from IMPORTANT ARCHIVE \
                       RECORD [ALPHA-0]?",
            expected_code: "ORION-7492-SIGMA",
        },
        NeedleSpec {
            label: "tier-128K",
            target_token_pos: 120_000,
            record_text: "\nIMPORTANT ARCHIVE RECORD [SECTOR-128K]: The sector 128K docking \
                          passcode is LYRA-4821-OMEGA.\n",
            question: "What is the sector 128K docking passcode from IMPORTANT ARCHIVE RECORD \
                       [SECTOR-128K]?",
            expected_code: "LYRA-4821-OMEGA",
        },
        NeedleSpec {
            label: "tier-256K",
            target_token_pos: 248_000,
            record_text: "\nIMPORTANT ARCHIVE RECORD [SECTOR-256K]: The sector 256K telemetry \
                          override code is DRACO-9137-KAPPA.\n",
            question: "What is the sector 256K telemetry override code from IMPORTANT ARCHIVE \
                       RECORD [SECTOR-256K]?",
            expected_code: "DRACO-9137-KAPPA",
        },
        NeedleSpec {
            label: "tier-512K",
            target_token_pos: 508_000,
            record_text: "\nIMPORTANT ARCHIVE RECORD [SECTOR-512K]: The sector 512K deep-space \
                          beacon code is CYGNUS-6053-ZETA.\n",
            question: "What is the sector 512K deep-space beacon code from IMPORTANT ARCHIVE \
                       RECORD [SECTOR-512K]?",
            expected_code: "CYGNUS-6053-ZETA",
        },
        NeedleSpec {
            label: "tier-1M",
            target_token_pos: 1_024_000,
            record_text: "\nIMPORTANT ARCHIVE RECORD [SECTOR-1M]: The sector 1M final mission \
                          recovery key is PHOENIX-3318-APEX.\n",
            question: "What is the sector 1M final mission recovery key from IMPORTANT ARCHIVE \
                       RECORD [SECTOR-1M]?",
            expected_code: "PHOENIX-3318-APEX",
        },
    ];

    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", tok_path.display()))?;

    println!("================================================================================");
    println!(
        " {} | Qwen4 128K -> 256K -> 512K -> 1M Real-Hardware Benchmark",
        DefaultBackend::NAME
    );
    println!("================================================================================");

    let t_tok = Instant::now();
    let (corpus_tokens, needle_positions) =
        build_corpus_tokens(&tokenizer, final_tokens, &needles)?;
    println!(
        "[prep] Built {} deterministic corpus tokens in {:.2}s (needles: {:?})",
        corpus_tokens.len(),
        t_tok.elapsed().as_secs_f64(),
        needle_positions
    );

    let pid = std::process::id();
    let spill_dir = std::env::temp_dir().join(format!("tensa-1m-bench-spill-{pid}"));
    let snap_dir = std::env::temp_dir().join(format!("tensa-1m-bench-snaps-{pid}"));
    let _ = fs::remove_dir_all(&spill_dir);
    let _ = fs::remove_dir_all(&snap_dir);
    fs::create_dir_all(&spill_dir)?;
    fs::create_dir_all(&snap_dir)?;

    let load_opts = ModelLoadOptions {
        kv_snapshot_dir: Some(snap_dir.clone()),
        ..ModelLoadOptions::default()
    };

    let t_load = Instant::now();
    let model = Qwen4Model::<DefaultBackend>::from_dir_with_load_options(&model_dir, &load_opts)
        .with_context(|| format!("failed to load model from {}", model_dir.display()))?;
    let load_secs = t_load.elapsed().as_secs_f64();
    let eos_ids = model.config().all_eos_token_ids();
    let eos_id_i32 = eos_ids.first().copied().unwrap_or(0) as i32;
    let tc = &model.config().text_config;

    // One 1M-capacity GPU cache (hot_tokens = 16,384 -> ~444 MiB GPU+RAM).
    let pcfg = PagedKvConfig::new(MAX_CTX_1M, HOT_PAGES_16K, QsaKvMode::PagedQ4Nvme)?
        .with_spill_dir(spill_dir.clone());
    let mut parent_cache =
        ModelCache::new_paged(model.ctx(), tc, &pcfg, eos_id_i32, model.gdn_state_dtype())?;
    println!(
        "[init] Loaded model in {:.2}s | 1M ModelCache allocated: {:.1} MiB (hot={} tok, \
         max_ctx={})",
        load_secs,
        (parent_cache.memory_bytes() as f64) / (1024.0 * 1024.0),
        HOT_PAGES_16K * PAGE_TOKENS,
        MAX_CTX_1M
    );

    let cancel = AtomicBool::new(false);
    let mut cursor = 0usize;
    let mut cumulative_prefill_secs = 0.0_f64;
    let mut reports = Vec::with_capacity(active_tiers.len());

    for &(tier_name, target_tokens, latest_needle_idx) in active_tiers {
        println!(
            "\n--------------------------------------------------------------------------------"
        );
        println!(
            " Tier {tier_name}: Prefilling {cursor} -> {target_tokens} (+{} tokens)",
            target_tokens - cursor
        );
        println!(
            "--------------------------------------------------------------------------------"
        );

        let tier_start_cursor = cursor;
        let mut inc_secs = 0.0_f64;
        while cursor < target_tokens {
            let next = (cursor + PROGRESS_STEP_TOKENS).min(target_tokens);
            let t_step = Instant::now();
            model.prefill_only(&corpus_tokens[cursor..next], &mut parent_cache, &cancel)?;
            let dt = t_step.elapsed().as_secs_f64();
            inc_secs += dt;
            cumulative_prefill_secs += dt;
            let step_toks = next - cursor;
            cursor = next;
            let slots = spilled_slots_count(&parent_cache);
            println!(
                "  [prefill {tier_name}] {:>7}/{} tok | step {:.1} tok/s ({:.2}s) | cum {:.1} \
                 tok/s | kv={:.1} MiB | spill={:.1} MiB",
                cursor,
                target_tokens,
                (step_toks as f64) / dt.max(1e-6),
                dt,
                (cursor as f64) / cumulative_prefill_secs.max(1e-6),
                (parent_cache.memory_bytes() as f64) / (1024.0 * 1024.0),
                (slots as f64) * 40960.0 / (1024.0 * 1024.0),
            );
        }

        let inc_tokens = cursor - tier_start_cursor;
        let inc_tok_s = (inc_tokens as f64) / inc_secs.max(1e-6);
        let cum_tok_s = (cursor as f64) / cumulative_prefill_secs.max(1e-6);
        let kv_memory_mib = (parent_cache.memory_bytes() as f64) / (1024.0 * 1024.0);
        let spilled_cold_slots = spilled_slots_count(&parent_cache);
        let nvme_spill_mib = (spilled_cold_slots as f64) * 40960.0 / (1024.0 * 1024.0);

        // 1. Save Persistent NVMe KV Snapshot FIRST (before forks mark slots shared -> hits APFS
        //    zero-copy clone fast path!).
        let snap_name = format!("bench-{}", tier_name.to_ascii_lowercase());
        let t_save = Instant::now();
        let saved_info = model.save_cache_snapshot(
            &mut parent_cache,
            &corpus_tokens[..cursor],
            &snap_name,
            true,
        )?;
        let snapshot_save_ms = t_save.elapsed().as_secs_f64() * 1e3;
        let state_mib = (saved_info.state_bin_bytes as f64) / (1024.0 * 1024.0);
        let spill_mib = (saved_info.spill_file_bytes as f64) / (1024.0 * 1024.0);
        let total_mib = (saved_info.total_disk_bytes as f64) / (1024.0 * 1024.0);
        println!(
            "  [snapshot save {tier_name}] `{snap_name}` saved in {:.1} ms (state={:.1} MiB, \
             spill={:.1} MiB, total={:.1} MiB)",
            snapshot_save_ms, state_mib, spill_mib, total_mib
        );

        // 2. O(1) CoW fork + Live Needle-in-a-Haystack checks (early ~2K needle + tier needle).
        let mut live_checks = Vec::new();
        let mut first_fork_ms = 0.0_f64;
        for (check_idx, &n_idx) in [0usize, latest_needle_idx].iter().enumerate() {
            let t_fork = Instant::now();
            let mut fork_cache = model.clone_cache(&parent_cache)?;
            let fork_ms = t_fork.elapsed().as_secs_f64() * 1e3;
            if check_idx == 0 {
                first_fork_ms = fork_ms;
            }
            let pos = needle_positions
                .get(n_idx)
                .map_or(needles[n_idx].target_token_pos, |x| x.1);
            let res = run_needle_query(
                &model,
                &tokenizer,
                &eos_ids,
                &mut fork_cache,
                &needles[n_idx],
                pos,
                cursor,
            )?;
            println!(
                "  [live needle {tier_name}] {:<10} (dist={:>7} tok) | match={} | {:.1} ms | \
                 out={}",
                res.label, res.distance_tokens, res.matched, res.latency_ms, res.output
            );
            live_checks.push(res);
            drop(fork_cache);
        }

        // 3. Sustained 64-token decode speed at this exact context depth via CoW fork.
        let mut dec_fork = model.clone_cache(&parent_cache)?;
        let (decode_tokens, decode_secs, decode_tok_s) =
            run_decode_bench(&model, &tokenizer, &eos_ids, &mut dec_fork)?;
        println!(
            "  [decode {tier_name}] gen={} tok in {:.2}s -> {:.1} tok/s (MTP K=2)",
            decode_tokens, decode_secs, decode_tok_s
        );
        drop(dec_fork);

        // 4. Cold reload persisted NVMe snapshot into a fresh cache (0 re-prefill, 0 overlay files)
        //    and verify needle recall on the earliest cold needle (~2K tokens -> up to 1M
        //    distance!).
        let t_reload = Instant::now();
        let mut loaded = model.load_cache_snapshot(&snap_name)?;
        let snapshot_cold_load_ms = t_reload.elapsed().as_secs_f64() * 1e3;
        let overlay_files_on_load = usize::from(loaded.cache.layers.iter().any(|l| {
            matches!(
                l,
                LayerCache::QsaPagedQ4 {
                    cold_store: Some(cs),
                    ..
                } if cs.spill_path().is_some()
            )
        }));
        let speedup_vs_prefill = (cumulative_prefill_secs * 1e3) / snapshot_cold_load_ms.max(0.001);

        let early_pos = needle_positions
            .first()
            .map_or(needles[0].target_token_pos, |x| x.1);
        let reloaded_check = run_needle_query(
            &model,
            &tokenizer,
            &eos_ids,
            &mut loaded.cache,
            &needles[0],
            early_pos,
            cursor,
        )?;
        println!(
            "  [snapshot load {tier_name}] Cold reload in {:.1} ms ({:.0}x faster than prefill, \
             overlay_files={}) | early-2K match={} | out={}",
            snapshot_cold_load_ms,
            speedup_vs_prefill,
            overlay_files_on_load,
            reloaded_check.matched,
            reloaded_check.output
        );
        drop(loaded);
        let _ = model.delete_cache_snapshot(&snap_name);

        reports.push(TierReport {
            tier: tier_name.to_owned(),
            target_tokens,
            actual_tokens: cursor,
            incremental_tokens: inc_tokens,
            incremental_prefill_secs: inc_secs,
            incremental_prefill_tok_s: inc_tok_s,
            cumulative_prefill_secs,
            cumulative_prefill_tok_s: cum_tok_s,
            kv_memory_mib,
            spilled_cold_slots,
            nvme_spill_mib,
            cow_fork_ms: first_fork_ms,
            decode_tokens,
            decode_secs,
            decode_tok_s,
            live_needle_checks: live_checks,
            snapshot_save_ms,
            snapshot_state_bin_mib: state_mib,
            snapshot_spill_mib: spill_mib,
            snapshot_total_disk_mib: total_mib,
            snapshot_cold_load_ms,
            snapshot_speedup_vs_prefill: speedup_vs_prefill,
            snapshot_overlay_files_on_load: overlay_files_on_load,
            reloaded_needle_check: reloaded_check,
        });
    }

    drop(parent_cache);
    let remaining_spill_files = count_files_in_dir(&spill_dir);
    let _ = fs::remove_dir_all(&spill_dir);
    let _ = fs::remove_dir_all(&snap_dir);

    println!("\n================================================================================");
    println!(" SUMMARY TABLE (Qwen4-35B-A3B, PagedQ4Nvme, hot=16,384 tok, max_ctx=1M)");
    println!("================================================================================");
    println!(
        "| Tier | Tokens | Cum Prefill | Prefill tok/s | KV RAM+VRAM | NVMe Spill | Decode tok/s \
         | Snap Save | Snap Reload | Reload Speedup | Early-2K | Tier Needle | Reload Needle |"
    );
    println!(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | \
         :---: |"
    );
    for r in &reports {
        let early_ok = r.live_needle_checks.first().is_some_and(|c| c.matched);
        let tier_ok = r.live_needle_checks.get(1).is_some_and(|c| c.matched);
        println!(
            "| {} | {} | {:.1}s | {:.1} | {:.1} MiB | {:.2} GiB | {:.1} | {:.1} ms | {:.1} ms | \
             {:.0}x | {} | {} | {} |",
            r.tier,
            r.actual_tokens,
            r.cumulative_prefill_secs,
            r.cumulative_prefill_tok_s,
            r.kv_memory_mib,
            r.nvme_spill_mib / 1024.0,
            r.decode_tok_s,
            r.snapshot_save_ms,
            r.snapshot_cold_load_ms,
            r.snapshot_speedup_vs_prefill,
            if early_ok { "PASS" } else { "FAIL" },
            if tier_ok { "PASS" } else { "FAIL" },
            if r.reloaded_needle_check.matched {
                "PASS"
            } else {
                "FAIL"
            },
        );
    }
    println!("Spill files leaked after drop: {remaining_spill_files}");
    println!("================================================================================");

    let full_report = FullBenchReport {
        backend: DefaultBackend::NAME.to_owned(),
        model_dir: model_dir.display().to_string(),
        load_secs,
        max_ctx: MAX_CTX_1M,
        hot_tokens: HOT_PAGES_16K * PAGE_TOKENS,
        tiers: reports,
    };

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(&full_report)?;
        fs::write(&out_path, json)?;
        println!("Wrote JSON benchmark report -> {}", out_path.display());
    }

    Ok(())
}
