//! Real-hardware Big-Context Benchmark for Qwen4-35B-A3B (`32K / 64K / 128K`+):
//! - Uses default `PagedKvPolicy::Auto` (`<= 32,768` -> `ContiguousBf16`, `> 32,768` ->
//!   `PagedQ4Nvme` with 16K hot pool + lazy NVMe spill).
//! - Builds diverse deterministic synthetic operational logs (not repeated sentences) with 3
//!   distinct Needle-in-a-Haystack facts placed at 10% (Early / Cold), 50% (Middle / Cold), and 90%
//!   (Late / Hot-or-Recent).
//! - Measures:
//!   1. Prefill throughput per 16K slice (hot vs NVMe-spilling) and overall tok/s.
//!   2. Real `ModelCache` RAM/VRAM bytes and NVMe spill file bytes on disk.
//!   3. 3-depth Needle recall via CoW-forked queries (MTP K=2).
//!   4. Sustained 64-token decode throughput (TTFT + steady-state tok/s) under MTP K=2 and K=0.
#![forbid(unsafe_code)]

use std::{
    fmt::Write as _, io::Write as _, ops::ControlFlow, path::PathBuf, sync::atomic::AtomicBool,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use tensa_qwen4::engine::{
    DefaultBackend, LayerCache, ModelCache, ModelLoadOptions, Qwen4Model, SamplingConfig,
};
use tensa_qwen4_backend::Backend;
use tokenizers::Tokenizer;

struct TierSpec {
    label: &'static str,
    target_tokens: usize,
    cache_cap: u32,
    early_code: &'static str,
    mid_code: &'static str,
    late_code: &'static str,
}

const ALL_TIERS: &[TierSpec] = &[
    TierSpec {
        label: "32K",
        target_tokens: 31_500,
        cache_cap: 32_768,
        early_code: "HELIOS-3210-ALPHA",
        mid_code: "CYGNUS-3250-BETA",
        late_code: "POLARIS-3290-GAMMA",
    },
    TierSpec {
        label: "64K",
        target_tokens: 63_500,
        cache_cap: 65_536,
        early_code: "TITAN-6410-OMEGA",
        mid_code: "LYRA-6450-SIGMA",
        late_code: "DRACO-6490-DELTA",
    },
    TierSpec {
        label: "128K",
        target_tokens: 127_500,
        cache_cap: 131_072,
        early_code: "HYPERION-1281-ZETA",
        mid_code: "ANDROMEDA-1285-KAPPA",
        late_code: "CASSIOPEIA-1289-THETA",
    },
    TierSpec {
        label: "256K",
        target_tokens: 255_500,
        cache_cap: 262_144,
        early_code: "CENTAURI-2561-LAMBDA",
        mid_code: "PROXIMA-2565-OMICRON",
        late_code: "ALTAIR-2569-UPSILON",
    },
];

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn pick<'a>(&mut self, items: &'a [&'a str]) -> &'a str {
        let idx = (self.next_u64() as usize) % items.len();
        items.get(idx).copied().unwrap_or("")
    }
}

fn build_haystack_with_needles(
    tokenizer: &Tokenizer,
    tier: &TierSpec,
) -> Result<(Vec<u32>, [usize; 3])> {
    const REGIONS: &[&str] = &[
        "us-west-2",
        "us-east-1",
        "eu-central-1",
        "ap-northeast-1",
        "eu-west-2",
        "ap-southeast-1",
        "sa-east-1",
        "ca-central-1",
    ];
    const SERVICES: &[&str] = &[
        "telemetry-ingest",
        "orbital-router",
        "ledger-settlement",
        "kv-compactor",
        "edge-gateway",
        "scheduler-core",
        "thermal-monitor",
        "artifact-replicator",
        "quota-arbiter",
        "mesh-discovery",
    ];
    const ACTIONS: &[&str] = &[
        "completed checkpoint verification",
        "rotated ephemeral session keys",
        "rebalanced shard partitions across availability zones",
        "flushed write-ahead journal segments to NVMe array",
        "reconciled heartbeat quorum with standby replica",
        "throttled burst ingestion queue within SLA budget",
        "validated checksums for archived telemetry bundle",
        "evicted stale routing entries after topology shift",
    ];
    const NOTES: &[&str] = &[
        "thermal margin nominal; no operator intervention required",
        "p99 tail latency remained below target threshold throughout window",
        "retry counter incremented once due to transient link jitter",
        "background scrubber reported zero bit-rot anomalies",
        "failover dry-run confirmed sub-second leader election",
        "bandwidth utilization peaked briefly during snapshot sync",
    ];

    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15 ^ (tier.target_tokens as u64));
    let header = "<|im_start|>user\nYou are reviewing a long multi-cluster operational audit \
                  archive. Read every entry carefully; specific CRITICAL AUDIT RECORD entries \
                  contain authorization codes you will be asked to retrieve.\n\n";
    let mut ids = tokenizer
        .encode(header, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();

    let early_target = tier.target_tokens / 10;
    let mid_target = tier.target_tokens / 2;
    let late_target = (tier.target_tokens * 9) / 10;
    let mut placed = [false; 3];
    let mut needle_pos = [0_usize; 3];

    let mut entry_id: u64 = 10_000;
    let mut chunk_buf = String::with_capacity(8192);
    while ids.len() < tier.target_tokens {
        chunk_buf.clear();
        for _ in 0..24 {
            entry_id += 1;
            let day = 1 + (rng.next_u64() % 28);
            let hour = rng.next_u64() % 24;
            let min = rng.next_u64() % 60;
            let sec = rng.next_u64() % 60;
            let region = rng.pick(REGIONS);
            let svc = rng.pick(SERVICES);
            let act = rng.pick(ACTIONS);
            let note = rng.pick(NOTES);
            let lat_ms = 12 + (rng.next_u64() % 480);
            let qps = 400 + (rng.next_u64() % 19_500);
            let _ = writeln!(
                chunk_buf,
                "[2026-12-{day:02}T{hour:02}:{min:02}:{sec:02}Z] event={entry_id} region={region} \
                 svc={svc} {act} (p99={lat_ms}ms, qps={qps}; {note})."
            );
        }
        let encoded = tokenizer
            .encode(chunk_buf.as_str(), false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        ids.extend_from_slice(encoded.get_ids());

        if !placed[0] && ids.len() >= early_target {
            needle_pos[0] = ids.len();
            let s = format!(
                "\nCRITICAL AUDIT RECORD (EARLY): The primary vault authorization code for Sector \
                 Alpha is {}.\n\n",
                tier.early_code
            );
            ids.extend_from_slice(
                tokenizer
                    .encode(s.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                    .get_ids(),
            );
            placed[0] = true;
        }
        if !placed[1] && ids.len() >= mid_target {
            needle_pos[1] = ids.len();
            let s = format!(
                "\nCRITICAL AUDIT RECORD (MIDDLE): The emergency orbital docking passphrase for \
                 Relay Beta is {}.\n\n",
                tier.mid_code
            );
            ids.extend_from_slice(
                tokenizer
                    .encode(s.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                    .get_ids(),
            );
            placed[1] = true;
        }
        if !placed[2] && ids.len() >= late_target {
            needle_pos[2] = ids.len();
            let s = format!(
                "\nCRITICAL AUDIT RECORD (LATE): The final cryogenic override key for Module \
                 Gamma is {}.\n\n",
                tier.late_code
            );
            ids.extend_from_slice(
                tokenizer
                    .encode(s.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                    .get_ids(),
            );
            placed[2] = true;
        }
    }

    ids.truncate(tier.target_tokens);
    Ok((ids, needle_pos))
}

#[allow(clippy::disallowed_methods)]
fn spill_stats<B: Backend>(cache: &ModelCache<B>) -> (u64, u64, Option<PathBuf>) {
    let mut total_slots = 0_u64;
    let mut spill_path: Option<PathBuf> = None;
    for l in &cache.layers {
        if let LayerCache::QsaPagedQ4 {
            cold_store: Some(cs),
            ..
        } = l
        {
            total_slots = cs.allocated_slots();
            if spill_path.is_none() {
                spill_path = cs.spill_path();
            }
        }
    }
    let disk_bytes = spill_path
        .as_ref()
        .and_then(|p| std::fs::metadata(p).ok())
        .map_or(0, |m| m.len());
    (total_slots, disk_bytes, spill_path)
}

#[allow(clippy::print_stdout, clippy::disallowed_methods)]
fn run_query(
    model: &Qwen4Model<DefaultBackend>,
    tokenizer: &Tokenizer,
    base_cache: &ModelCache<DefaultBackend>,
    eos_ids: &[u32],
    question: &str,
    max_tokens: usize,
    mtp_k: usize,
) -> Result<(String, usize, f64, f64)> {
    let mut fork = model.clone_cache(base_cache)?;
    let q_str =
        format!("\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n");
    let q_ids = tokenizer
        .encode(q_str.as_str(), false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let mut out_ids = Vec::new();
    let t_start = Instant::now();
    let mut ttft_s = 0.0_f64;
    let _ = model.generate_streaming_with_cache(
        &mut fork,
        &q_ids,
        max_tokens,
        eos_ids,
        mtp_k,
        SamplingConfig::default(),
        None,
        |tok| {
            if out_ids.is_empty() {
                ttft_s = t_start.elapsed().as_secs_f64();
            }
            out_ids.push(tok);
            ControlFlow::Continue(())
        },
    )?;
    let total_s = t_start.elapsed().as_secs_f64();
    let text = tokenizer
        .decode(&out_ids, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok((text, out_ids.len(), ttft_s, total_s))
}

#[allow(clippy::print_stdout, clippy::disallowed_methods)]
fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_target(false)
        .compact()
        .init();

    let args: Vec<String> = std::env::args().collect();
    let Some(model_dir_str) = args.get(1) else {
        bail!("usage: paged_q4_big_context_bench <model_dir> <tokenizer_json> [32k,64k,128k]");
    };
    let model_dir = PathBuf::from(model_dir_str);
    let tok_path = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("tokenizer.json"));
    let tier_filter = args
        .get(3)
        .map_or("32k,64k,128k", String::as_str)
        .to_ascii_lowercase();
    let wanted: Vec<&str> = tier_filter.split(',').map(str::trim).collect();

    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;

    let t_load = Instant::now();
    let model = Qwen4Model::<DefaultBackend>::from_dir_with_load_options(
        &model_dir,
        &ModelLoadOptions::default(),
    )
    .with_context(|| format!("failed to load model from {}", model_dir.display()))?;
    let load_s = t_load.elapsed().as_secs_f64();
    let eos_ids = model.config().all_eos_token_ids();

    println!("\n================================================================================");
    println!(
        " {} | Qwen4-35B Big-Context Benchmark (default Auto >32K) | load={load_s:.2}s",
        DefaultBackend::NAME
    );
    println!("================================================================================");
    let _ = std::io::stdout().flush();

    for tier in ALL_TIERS {
        if !wanted.contains(&tier.label.to_ascii_lowercase().as_str()) {
            continue;
        }
        println!(
            "\n--- Tier {} (prompt={} tok, cache_cap={}) ---",
            tier.label, tier.target_tokens, tier.cache_cap
        );
        let (prompt_ids, needle_pos) = build_haystack_with_needles(&tokenizer, tier)?;
        let mut cache = model.new_cache(tier.cache_cap)?;
        let mode_str = if cache.is_paged() {
            "PagedQ4Nvme (Auto >32K)"
        } else {
            "ContiguousBf16 (Auto <=32K)"
        };
        let kv_mib = (cache.memory_bytes() as f64) / (1024.0 * 1024.0);
        let (_, init_disk, _) = spill_stats(&cache);
        println!(
            "  Mode: {mode_str} | KV RAM/VRAM: {kv_mib:.1} MiB | Initial spill disk: {init_disk} B"
        );
        println!(
            "  Needle token offsets: early={} (10%), mid={} (50%), late={} (90%)",
            needle_pos[0], needle_pos[1], needle_pos[2]
        );
        let _ = std::io::stdout().flush();

        // Incremental 16K prefill slices so we measure hot vs NVMe-spilling prefill speed!
        let cancel = AtomicBool::new(false);
        let slice_len = 16_384_usize;
        let t_pf_all = Instant::now();
        let mut done = 0_usize;
        for (si, slice) in prompt_ids.chunks(slice_len).enumerate() {
            let t_sl = Instant::now();
            model.prefill_only(slice, &mut cache, &cancel)?;
            let dt = t_sl.elapsed().as_secs_f64();
            done += slice.len();
            let (slots, disk_b, _) = spill_stats(&cache);
            println!(
                "  Prefill slice #{si} ({:>6}..{:>6}, {:>5} tok): {:>6.2}s ({:>6.0} tok/s) | \
                 cold_slots={slots} disk={:.1} MiB",
                done - slice.len(),
                done,
                slice.len(),
                dt,
                (slice.len() as f64) / dt.max(1e-6),
                (disk_b as f64) / (1024.0 * 1024.0)
            );
            let _ = std::io::stdout().flush();
        }
        let pf_total_s = t_pf_all.elapsed().as_secs_f64();
        let (final_slots, final_disk_b, spill_path) = spill_stats(&cache);
        println!(
            "  >> Prefill TOTAL: {} tok in {:.2}s ({:.0} tok/s) | KV={:.1} MiB | NVMe spill={:.1} \
             MiB ({final_slots} pages)",
            prompt_ids.len(),
            pf_total_s,
            (prompt_ids.len() as f64) / pf_total_s.max(1e-6),
            kv_mib,
            (final_disk_b as f64) / (1024.0 * 1024.0)
        );
        let _ = std::io::stdout().flush();

        // 3-Depth Needle Recall via CoW fork (MTP K=2)
        let queries = [
            (
                "Early (10%)",
                "What is the exact primary vault authorization code for Sector Alpha? Reply with \
                 ONLY the code.",
                tier.early_code,
            ),
            (
                "Middle (50%)",
                "What is the exact emergency orbital docking passphrase for Relay Beta? Reply \
                 with ONLY the passphrase.",
                tier.mid_code,
            ),
            (
                "Late (90%)",
                "What is the exact final cryogenic override key for Module Gamma? Reply with ONLY \
                 the key.",
                tier.late_code,
            ),
        ];
        let mut hits = 0_usize;
        for (depth, q, expected) in queries {
            let (ans, ntok, ttft, total) =
                run_query(&model, &tokenizer, &cache, &eos_ids, q, 32, 2)?;
            let ok = ans.contains(expected);
            if ok {
                hits += 1;
            }
            println!(
                "  Needle [{depth:12}]: {} | expected={expected} | got={:?} | {ntok} tok \
                 (ttft={ttft:.2}s, total={total:.2}s)",
                if ok { "PASS" } else { "FAIL" },
                ans.trim()
            );
            let _ = std::io::stdout().flush();
        }
        println!("  >> Needle Recall Score: {hits}/3");

        // Sustained 64-token Decode Benchmark: MTP K=2 AND K=0 (single-token decode)
        let summary_q = "Summarize the three CRITICAL AUDIT RECORD entries (Sector Alpha, Relay \
                         Beta, and Module Gamma) and describe the overall operational status of \
                         the clusters in 3 concise sentences.";
        for (label, mtp_k) in [("Decode MTP K=2", 2_usize), ("Decode K=0 (1-tok)", 0_usize)] {
            let (ans, ntok, ttft, total) =
                run_query(&model, &tokenizer, &cache, &eos_ids, summary_q, 64, mtp_k)?;
            let gen_s = (total - ttft).max(1e-6);
            let steady_tps = if ntok > 1 {
                ((ntok - 1) as f64) / gen_s
            } else {
                0.0
            };
            let overall_tps = (ntok as f64) / total.max(1e-6);
            println!(
                "  {label:18}: {ntok} tok | TTFT={ttft:.2}s | steady={steady_tps:.1} tok/s | \
                 overall={overall_tps:.1} tok/s"
            );
            let preview: String = ans.replace('\n', " ").chars().take(180).collect();
            println!("    out: {preview}");
            let _ = std::io::stdout().flush();
        }

        drop(cache);
        if let Some(p) = spill_path {
            println!(
                "  Cleanup check: spill file exists after drop = {}",
                p.exists()
            );
        }
        let _ = std::io::stdout().flush();
    }

    println!("\n================================================================================");
    Ok(())
}
