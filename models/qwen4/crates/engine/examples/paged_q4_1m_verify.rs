//! Real-hardware Phase 4 verification of Qwen4 1M Paged Q4 + INT8 Indexer + NVMe Cold-Page KV
//! (`clade:DES-458`) on `Qwen4-35B-A3B-oQ4e-mtp`:
//!   1. Short-context throughput comparison: default `ContiguousBf16` vs zero-sync `PagedQ4Nvme`.
//!   2. Long-context (~5.5K tokens > 2048 sparse threshold) Needle-in-a-Haystack with forced NVMe
//!      spill (`hot_tokens = 1024`, >80% KV evicted to SSD) + Lightning MTP (`K=2`).
//!   3. Zero-copy CoW `clone_on_gpu` fork on the spilled NVMe cache + leak-free temp cleanup.
//!   4. Real 1,048,576-token (1M) GPU `ModelCache` allocation verifying `< 1 GiB` RAM + VRAM.
#![forbid(unsafe_code)]

use std::{ops::ControlFlow, path::PathBuf, time::Instant};

use anyhow::{Context, Result, bail};
use tensa_qwen4::engine::{
    DefaultBackend, LayerCache, ModelCache, ModelLoadOptions, PAGE_TOKENS, PagedKvConfig,
    QsaKvMode, Qwen4Model, SamplingConfig,
};
use tensa_qwen4_backend::Backend;
use tokenizers::Tokenizer;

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
        bail!("usage: paged_q4_1m_verify <model_dir> [tokenizer_json]");
    };
    let model_dir = PathBuf::from(model_dir_str);
    let tok_path = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("tokenizer.json"));
    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;

    let t_load = Instant::now();
    let model = Qwen4Model::<DefaultBackend>::from_dir_with_load_options(
        &model_dir,
        &ModelLoadOptions::default(),
    )
    .with_context(|| format!("failed to load model from {}", model_dir.display()))?;
    let load_secs = t_load.elapsed().as_secs_f64();
    let eos_ids = model.config().all_eos_token_ids();
    let tc = &model.config().text_config;

    println!("\n========================================================================");
    println!(
        " {} | Qwen4 1M Paged Q4+NVMe Real-Hardware Verification | load={load_secs:.2}s",
        DefaultBackend::NAME
    );
    println!("========================================================================");

    // 1. Short-context baseline: ContiguousBf16 vs PagedQ4Nvme (zero-sync hot pool)
    let short_prompt = "<|im_start|>user\nExplain in two concise sentences how sparse attention \
                        keeps long-context decoding \
                        fast.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
    let short_ids = tokenizer
        .encode(short_prompt, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();

    // Warmup
    let mut warm_cache = model.new_cache(512)?;
    let _ = model.generate_streaming_with_cache(
        &mut warm_cache,
        &short_ids,
        8,
        &eos_ids,
        2,
        SamplingConfig::default(),
        None,
        |_| ControlFlow::Continue(()),
    )?;
    drop(warm_cache);

    // Measured ContiguousBf16 (default path)
    let mut contig_cache = model.new_cache(1024)?;
    let mut contig_toks = Vec::new();
    let t0 = Instant::now();
    let _ = model.generate_streaming_with_cache(
        &mut contig_cache,
        &short_ids,
        64,
        &eos_ids,
        2,
        SamplingConfig::default(),
        None,
        |t| {
            contig_toks.push(t);
            ControlFlow::Continue(())
        },
    )?;
    let contig_dt = t0.elapsed().as_secs_f64();
    let contig_text = tokenizer
        .decode(&contig_toks, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    println!(
        "[1a] ContiguousBf16 (default) | gen={} tok | {:.1} tok/s | mem={:.1} MiB",
        contig_toks.len(),
        (contig_toks.len() as f64) / contig_dt.max(1e-6),
        (contig_cache.memory_bytes() as f64) / (1024.0 * 1024.0)
    );
    println!("     out: {}", contig_text.replace('\n', " "));
    drop(contig_cache);

    // Measured PagedQ4Nvme (zero-sync when ctx <= hot_tokens)
    let pcfg_short = PagedKvConfig::new(1024, 16, QsaKvMode::PagedQ4Nvme)?;
    let eos_id_i32 = eos_ids.first().copied().unwrap_or(0) as i32;
    let mut paged_short = ModelCache::new_paged(
        model.ctx(),
        tc,
        &pcfg_short,
        eos_id_i32,
        model.gdn_state_dtype(),
    )?;
    let mut paged_toks = Vec::new();
    let t1 = Instant::now();
    let _ = model.generate_streaming_with_cache(
        &mut paged_short,
        &short_ids,
        64,
        &eos_ids,
        2,
        SamplingConfig::default(),
        None,
        |t| {
            paged_toks.push(t);
            ControlFlow::Continue(())
        },
    )?;
    let paged_dt = t1.elapsed().as_secs_f64();
    let paged_text = tokenizer
        .decode(&paged_toks, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    println!(
        "[1b] PagedQ4Nvme (zero-sync)  | gen={} tok | {:.1} tok/s | mem={:.1} MiB",
        paged_toks.len(),
        (paged_toks.len() as f64) / paged_dt.max(1e-6),
        (paged_short.memory_bytes() as f64) / (1024.0 * 1024.0)
    );
    println!("     out: {}", paged_text.replace('\n', " "));
    drop(paged_short);

    // 2. Long-context Needle-in-a-Haystack WITH FORCED NVMe SPILL (> 5,000 tokens, hot_tokens =
    //    1,024)
    let filler_sentence = "The telemetry subsystem records periodic sensor readings across the \
                           orbital relay network, checking nominal thermal margins, solar panel \
                           bus voltages, reaction wheel speeds, and attitude control stability. ";
    let mut doc = String::from(
        "<|im_start|>user\nRead the following operational log carefully and answer the question \
         at the end.\n\n",
    );
    for _ in 0..8 {
        doc.push_str(filler_sentence);
    }
    doc.push_str(
        "\nIMPORTANT ARCHIVE RECORD: The primary launch authorization code is ORION-7492-SIGMA, \
         and the backup beacon code is VEGA-3184-DELTA.\n",
    );
    for _ in 0..150 {
        doc.push_str(filler_sentence);
    }
    let prefix_ids = tokenizer
        .encode(doc.as_str(), false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let q1_ids = tokenizer
        .encode(
            "\n\nQuestion: What is the exact primary launch authorization code mentioned in the \
             log? Reply with ONLY the \
             code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            false,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let q2_ids = tokenizer
        .encode(
            "\n\nQuestion: What is the exact backup beacon code mentioned in the log? Reply with \
             ONLY the code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            false,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();

    let total_ctx = (prefix_ids.len() + q1_ids.len().max(q2_ids.len()) + 128) as u32;
    let hot_pages = 16_u32; // 1,024 hot tokens -> >80% of 5.5K prompt evicted to NVMe SSD!
    let pcfg_spill = PagedKvConfig::new(
        total_ctx.next_multiple_of(PAGE_TOKENS),
        hot_pages,
        QsaKvMode::PagedQ4Nvme,
    )?;
    let mut spill_cache = ModelCache::new_paged(
        model.ctx(),
        tc,
        &pcfg_spill,
        eos_id_i32,
        model.gdn_state_dtype(),
    )?;
    let t_pf = Instant::now();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    model.prefill_only(&prefix_ids, &mut spill_cache, &cancel)?;
    let pf_dt = t_pf.elapsed().as_secs_f64();
    let spill_path = spill_cache
        .layers
        .iter()
        .find_map(|l| match l {
            LayerCache::QsaPagedQ4 {
                cold_store: Some(cs),
                ..
            } => cs.spill_path(),
            _ => None,
        })
        .context("missing lazily created NVMe spill file after eviction")?;
    let spilled_slots = spill_cache
        .layers
        .iter()
        .find_map(|l| match l {
            LayerCache::QsaPagedQ4 {
                cold_store: Some(cs),
                ..
            } => Some(cs.allocated_slots()),
            _ => None,
        })
        .unwrap_or(0);
    println!(
        "\n[2] Long-Context Prefill | prompt={} tok | hot={} tok | spilled_cold_slots={} | {:.2}s \
         ({:.0} tok/s) | KV mem={:.1} MiB",
        prefix_ids.len(),
        hot_pages * PAGE_TOKENS,
        spilled_slots,
        pf_dt,
        (prefix_ids.len() as f64) / pf_dt.max(1e-6),
        (spill_cache.memory_bytes() as f64) / (1024.0 * 1024.0)
    );
    assert!(spilled_slots > 0, "expected cold pages spilled to NVMe!");

    // 2b. Persist the spilled NVMe cache as a named snapshot BEFORE mutating it with Q1!
    let t_save = Instant::now();
    let saved_info =
        model.save_cache_snapshot(&mut spill_cache, &prefix_ids, "m4-verify-snap", true)?;
    let save_ms = t_save.elapsed().as_secs_f64() * 1e3;
    println!(
        "[2b] Saved Persistent NVMe KV Snapshot `{}` in {:.1} ms (state={:.1} MiB, spill={:.1} \
         MiB, total={:.1} MiB)",
        saved_info.name,
        save_ms,
        (saved_info.state_bin_bytes as f64) / (1024.0 * 1024.0),
        (saved_info.spill_file_bytes as f64) / (1024.0 * 1024.0),
        (saved_info.total_disk_bytes as f64) / (1024.0 * 1024.0),
    );

    // 3. CoW Fork BEFORE asking Q1 & Q2 on parent vs forked child!
    let mut fork_cache = model.clone_cache(&spill_cache)?;

    let mut q1_out = Vec::new();
    let t_q1 = Instant::now();
    let _ = model.generate_streaming_with_cache(
        &mut spill_cache,
        &q1_ids,
        32,
        &eos_ids,
        2,
        SamplingConfig::default(),
        None,
        |t| {
            q1_out.push(t);
            ControlFlow::Continue(())
        },
    )?;
    let q1_text = tokenizer
        .decode(&q1_out, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    println!(
        "[2a] Parent NVMe Needle Recall (MTP K=2, {:.2}s): {}",
        t_q1.elapsed().as_secs_f64(),
        q1_text.trim()
    );
    assert!(
        q1_text.contains("ORION-7492-SIGMA"),
        "expected ORION-7492-SIGMA recalled from NVMe cold Q4 page, got: {q1_text:?}"
    );

    let mut q2_out = Vec::new();
    let t_q2 = Instant::now();
    let _ = model.generate_streaming_with_cache(
        &mut fork_cache,
        &q2_ids,
        32,
        &eos_ids,
        2,
        SamplingConfig::default(),
        None,
        |t| {
            q2_out.push(t);
            ControlFlow::Continue(())
        },
    )?;
    let q2_text = tokenizer
        .decode(&q2_out, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    println!(
        "[3]  CoW Fork NVMe Needle Recall (MTP K=2, {:.2}s): {}",
        t_q2.elapsed().as_secs_f64(),
        q2_text.trim()
    );
    assert!(
        q2_text.contains("VEGA-3184-DELTA"),
        "expected VEGA-3184-DELTA recalled on CoW fork, got: {q2_text:?}"
    );

    drop(spill_cache);
    assert!(
        spill_path.exists(),
        "spill file must survive while fork lives"
    );
    drop(fork_cache);
    assert!(
        !spill_path.exists(),
        "spill file leaked after parent and fork dropped: {}",
        spill_path.display()
    );
    println!("     CoW spill cleanup verified: 0 temp files leaked.");

    // 3b. Cold-reload the persisted NVMe KV snapshot after original caches were dropped!
    let t_reload = Instant::now();
    let mut loaded = model.load_cache_snapshot("m4-verify-snap")?;
    let reload_ms = t_reload.elapsed().as_secs_f64() * 1e3;
    assert_eq!(loaded.token_ids, prefix_ids);
    let overlay_created_on_load = loaded.cache.layers.iter().any(|l| {
        matches!(
            l,
            LayerCache::QsaPagedQ4 { cold_store: Some(cs), .. } if cs.spill_path().is_some()
        )
    });
    assert!(
        !overlay_created_on_load,
        "read-only snapshot mount must not create an overlay file before writes"
    );
    let mut loaded_fork = model.clone_cache(&loaded.cache)?;
    let mut rq1_out = Vec::new();
    let _ = model.generate_streaming_with_cache(
        &mut loaded.cache,
        &q1_ids,
        32,
        &eos_ids,
        2,
        SamplingConfig::default(),
        None,
        |t| {
            rq1_out.push(t);
            ControlFlow::Continue(())
        },
    )?;
    let rq1_text = tokenizer
        .decode(&rq1_out, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut rq2_out = Vec::new();
    let _ = model.generate_streaming_with_cache(
        &mut loaded_fork,
        &q2_ids,
        32,
        &eos_ids,
        2,
        SamplingConfig::default(),
        None,
        |t| {
            rq2_out.push(t);
            ControlFlow::Continue(())
        },
    )?;
    let rq2_text = tokenizer
        .decode(&rq2_out, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    println!(
        "[3b] Reloaded Persisted NVMe Snapshot in {:.1} ms (0 re-prefill!) -> Q1={}, CoW Q2={}",
        reload_ms,
        rq1_text.trim(),
        rq2_text.trim()
    );
    assert!(
        rq1_text.contains("ORION-7492-SIGMA"),
        "expected ORION-7492-SIGMA from reloaded snapshot, got: {rq1_text:?}"
    );
    assert!(
        rq2_text.contains("VEGA-3184-DELTA"),
        "expected VEGA-3184-DELTA from reloaded CoW fork, got: {rq2_text:?}"
    );
    drop(loaded_fork);
    drop(loaded);
    assert!(model.delete_cache_snapshot("m4-verify-snap")?);

    // 4. Default Auto policy (> 32K threshold) + Real 1,048,576-token (1M) ModelCache allocation
    let cache_32k = model.new_cache(32_768)?;
    assert!(
        !cache_32k.is_paged(),
        "default Auto policy must keep <= 32,768 tokens on ContiguousBf16"
    );
    drop(cache_32k);

    let cache_1m = model.new_cache(1_048_576)?;
    assert!(
        cache_1m.is_paged(),
        "default Auto policy must automatically activate PagedQ4Nvme for > 32,768 tokens"
    );
    let lazy_spill_created = cache_1m.layers.iter().any(|l| {
        matches!(
            l,
            LayerCache::QsaPagedQ4 { cold_store: Some(cs), .. } if cs.spill_path().is_some()
        )
    });
    assert!(
        !lazy_spill_created,
        "lazy NVMe cold store must not create any spill files before eviction"
    );
    let mem_1m_mib = (cache_1m.memory_bytes() as f64) / (1024.0 * 1024.0);
    println!(
        "\n[4] Default Auto (>32K) 1,048,576-token (1M) Real GPU ModelCache (hot=16,384 tok): \
         {:.1} MiB (< 1024 MiB, 0 disk spill files before eviction!)",
        mem_1m_mib
    );
    assert!(cache_1m.memory_bytes() < 1024 * 1024 * 1024);
    drop(cache_1m);

    println!("========================================================================\n");
    Ok(())
}
