//! Multi-agent serving governance & NVMe async spill microbenchmark (`clade:DES-477` V4-P6).
//!
//! Exercises the production scheduler, `PrefixCache` 50% pin budget, `wait_for_leader` fan-out
//! prefill deduplication, short-prompt priority with fairness cap, Prometheus `/metrics`
//! exposition, and `NvmeColdStore` `F_NOCACHE` async write-back in-flight read hits.
#![allow(clippy::print_stdout)]

use std::time::Instant;

use qwen4_rs_engine::{
    DEFAULT_MAX_SPILL_BYTES, NvmeColdStore, nvme_async_inflight_hits, q4_page_bytes,
};
use tensa_server::qwen4::actor::benchmark_multi_agent_governance;

fn main() -> anyhow::Result<()> {
    // 1. Benchmark NVMe cold store async write-back + in-flight RAM cache hit speed (64 x 40 KiB).
    let page_bytes =
        q4_page_bytes(2, 256).ok_or_else(|| anyhow::anyhow!("q4_page_bytes(2, 256) overflow"))?;
    let spill_dir = tempfile::tempdir()?;
    let mut store =
        NvmeColdStore::create_single(spill_dir.path(), page_bytes, 64, DEFAULT_MAX_SPILL_BYTES)?;
    let pages: Vec<Vec<u8>> = (0..64_u32)
        .map(|i| vec![u8::try_from((i * 31) & 0xFF).unwrap_or(0); page_bytes])
        .collect();

    let hits_before = nvme_async_inflight_hits();
    let t_write = Instant::now();
    for (idx, buf) in pages.iter().enumerate() {
        store.write_page(u32::try_from(idx).unwrap_or(0), buf)?;
    }
    let write_ms = t_write.elapsed().as_secs_f64() * 1e3;

    let mut read_buf = vec![0_u8; page_bytes];
    let t_read = Instant::now();
    // Read most-recently-spilled pages first to exercise the zero-roundtrip RAM in-flight cache.
    for (idx, expected) in pages.iter().enumerate().rev() {
        store.read_page(u32::try_from(idx).unwrap_or(0), &mut read_buf)?;
        assert_eq!(&read_buf, expected, "NVMe cold page {idx} payload mismatch");
    }
    let read_ms = t_read.elapsed().as_secs_f64() * 1e3;
    let hits_after = nvme_async_inflight_hits();
    drop(store);
    drop(spill_dir);

    // 2. Benchmark production multi-agent scheduler governance & Prometheus /metrics exposition.
    let t0 = Instant::now();
    let report = benchmark_multi_agent_governance(8, 2_048);
    let gov_us = t0.elapsed().as_micros();

    println!("=== V4-P6 Multi-Agent Governance & NVMe Async Spill Benchmark ===");
    println!(
        "Scheduler governance ({gov_us} us): fanout_tokens_saved={}, leader_dedups={}, \
         short_prioritized={}, long_admitted={}, pin_budget_enforced={}",
        report.fanout_tokens_saved,
        report.leader_dedups,
        report.short_prompts_prioritized,
        report.long_prompts_admitted,
        report.pin_budget_enforced,
    );
    println!(
        "NVMe ColdStore (64 x {} KiB = {} KiB): async_enqueue={write_ms:.2} ms, \
         read_verify={read_ms:.2} ms, inflight_ram_hits={}",
        page_bytes / 1024,
        (64 * page_bytes) / 1024,
        hits_after.saturating_sub(hits_before),
    );
    println!("--- Governance Prometheus Metrics ---");
    for line in report.prometheus_snapshot.lines() {
        if line.contains("keepwarm")
            || line.contains("wait_for_leader")
            || line.contains("short_prompt")
            || line.contains("contexts_pinned")
            || line.contains("nvme_async_inflight")
        {
            println!("{line}");
        }
    }
    assert!(report.fanout_tokens_saved == 7 * 2_048);
    assert!(report.leader_dedups >= 1);
    assert!(report.short_prompts_prioritized >= 1);
    assert!(report.long_prompts_admitted >= 1);
    assert!(report.pin_budget_enforced);
    Ok(())
}
