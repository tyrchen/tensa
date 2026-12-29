//! End-to-end 40-layer Qwen4-35B-A3B Direct `IOSurface` zero-copy ANE+Metal prefill & parity
//! benchmark.
//!
//! Usage:
//!   cargo run --release -p tensa-qwen4 --example ane_hetero_bench -- <model_dir> \
//!     [--ane auto|fp16|int8|off] [--lengths 1536,4096,8192] [--runs 2] \
//!     [--dump-dir <dir>] [--compare-dir <dir>]
#![allow(clippy::disallowed_methods, clippy::print_stdout)]

use std::{
    fs,
    ops::ControlFlow,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use half::bf16;
use tensa_qwen4::{
    core::AnePrefillPolicy,
    engine::{DefaultBackend, ModelLoadOptions, Qwen4Model, SamplingConfig},
};
use tensa_qwen4_backend::Backend as _;

fn rel_l2_bf16(ref_bytes: &[u8], test_bytes: &[u8]) -> Result<(f64, f64, f64)> {
    ensure!(
        ref_bytes.len() == test_bytes.len() && ref_bytes.len().is_multiple_of(2),
        "BF16 length mismatch: {} vs {}",
        ref_bytes.len(),
        test_bytes.len()
    );
    let (mut err2, mut ref2, mut max_abs, mut dot, mut nt) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&rb, &tb) in ref_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .zip(test_bytes.as_chunks::<2>().0)
    {
        let r = bf16::from_le_bytes(rb).to_f64();
        let t = bf16::from_le_bytes(tb).to_f64();
        let d = (t - r).abs();
        err2 += d * d;
        ref2 += r * r;
        dot += r * t;
        nt += t * t;
        if d > max_abs {
            max_abs = d;
        }
    }
    let rel = (err2 / ref2.max(1e-30)).sqrt();
    let cos = dot / (ref2 * nt).sqrt().max(1e-30);
    Ok((rel, max_abs, cos))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_dir = PathBuf::from(args.first().context(
        "usage: ane_hetero_bench <model_dir> [--ane auto|fp16|int8|off] [--lengths \
         1536,4096,8192] [--runs 2] [--dump-dir DIR] [--compare-dir DIR]",
    )?);

    let mut ane_policy = AnePrefillPolicy::Auto;
    let mut lengths: Vec<usize> = Vec::new();
    let mut runs = 2usize;
    let mut dump_dir: Option<PathBuf> = None;
    let mut compare_dir: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ane" => {
                i += 1;
                let raw = args.get(i).context("missing value for --ane")?;
                ane_policy = raw.parse().map_err(anyhow::Error::msg)?;
            }
            "--lengths" => {
                i += 1;
                let raw = args.get(i).context("missing value for --lengths")?;
                for part in raw.split(',') {
                    lengths.push(part.trim().parse::<usize>()?);
                }
            }
            "--runs" => {
                i += 1;
                runs = args
                    .get(i)
                    .context("missing value for --runs")?
                    .parse::<usize>()?;
            }
            "--dump-dir" => {
                i += 1;
                dump_dir = Some(PathBuf::from(
                    args.get(i).context("missing value for --dump-dir")?,
                ));
            }
            "--compare-dir" => {
                i += 1;
                compare_dir = Some(PathBuf::from(
                    args.get(i).context("missing value for --compare-dir")?,
                ));
            }
            other => anyhow::bail!("unknown argument: {other}"),
        }
        i += 1;
    }
    if lengths.is_empty() {
        lengths = vec![1536, 4096, 8192];
    }
    if let Some(d) = &dump_dir {
        fs::create_dir_all(d)?;
    }

    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "tensa_qwen4::engine::ane_hetero=info".into()),
        )
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .try_init();

    run_bench(
        &model_dir,
        ane_policy,
        &lengths,
        runs,
        dump_dir.as_deref(),
        compare_dir.as_deref(),
    )
}

fn run_bench(
    model_dir: &Path,
    ane_policy: AnePrefillPolicy,
    lengths: &[usize],
    runs: usize,
    dump_dir: Option<&Path>,
    compare_dir: Option<&Path>,
) -> Result<()> {
    let t_load = Instant::now();
    let opts = ModelLoadOptions {
        ane_prefill: ane_policy,
        ..ModelLoadOptions::default()
    };
    let model = Qwen4Model::<DefaultBackend>::from_dir_with_load_options(model_dir, &opts)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let mode_str = model.ane_hetero_mode().unwrap_or("native-gpu");
    println!(
        "=== 40-Layer Qwen4 Prefill & Parity (policy={ane_policy}, active={mode_str}, device={}, \
         load={load_s:.2}s, ple_disk={}, has_mtp={}) ===",
        model.ctx().device_name(),
        model.has_disk_ple(),
        model.has_mtp()
    );

    let max_len = lengths.iter().copied().max().unwrap_or(4096);
    let all_ids: Vec<u32> = (0..=max_len)
        .map(|k| {
            200u32
                + ((k as u32)
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223)
                    % 48_000)
        })
        .collect();
    let cancel = AtomicBool::new(false);
    let hc_d = (model.config().text_config.hc_count as usize)
        * (model.config().text_config.hidden_size as usize);

    for &len in lengths {
        let prompt = &all_ids[..len];
        let next_seed_tok = all_ids[len];
        let mut best_tps = 0.0f64;
        let mut best_s = f64::MAX;
        let mut final_h_bytes = vec![0u8; hc_d * 2];
        let mut gen_tokens: Vec<u32> = Vec::new();
        let mut hetero_chunks_used = 0usize;

        for r in 0..runs {
            let mut cache = model.new_cache((len + 64) as u32)?;
            let before = model.ane_hetero_chunks();
            let t0 = Instant::now();
            ensure!(
                model.prefill_only(prompt, &mut cache, &cancel)?,
                "prefill cancelled"
            );
            let elapsed = t0.elapsed().as_secs_f64();
            let used = model.ane_hetero_chunks() - before;
            let tps = (len as f64) / elapsed;
            ensure!(
                cache.processed_tokens == len as u32,
                "processed_tokens mismatch: {} vs {len}",
                cache.processed_tokens
            );

            if let Some(lh) = cache.last_h.as_ref() {
                model
                    .ctx()
                    .read_device_bytes_at(lh, 0, &mut final_h_bytes)?;
                let non_fin = final_h_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .filter(|&&b| !bf16::from_le_bytes(b).is_finite())
                    .count();
                ensure!(non_fin == 0, "non-finite last_h ({non_fin} elements)");
            }
            let mut toks = Vec::new();
            let _ = model.generate_streaming_with_cache(
                &mut cache,
                &[next_seed_tok],
                8,
                &[],
                0,
                SamplingConfig::default(),
                None,
                |tok| {
                    toks.push(tok);
                    ControlFlow::Continue(())
                },
            )?;
            println!(
                "  [len={len} run {}/{runs}] prefill={elapsed:.3}s ({tps:.1} tok/s) \
                 hetero_chunks={used} | next8={toks:?}",
                r + 1
            );
            if elapsed < best_s {
                best_s = elapsed;
                best_tps = tps;
                gen_tokens = toks;
                hetero_chunks_used = used;
            }
        }

        if let Some(d) = dump_dir {
            fs::write(d.join(format!("last_h_{len}.bin")), &final_h_bytes)?;
            let tok_str = gen_tokens
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            fs::write(d.join(format!("next8_{len}.txt")), tok_str)?;
        }
        if let Some(c) = compare_dir {
            let ref_h = fs::read(c.join(format!("last_h_{len}.bin")))?;
            let (rel, max_abs, cos) = rel_l2_bf16(&ref_h, &final_h_bytes)?;
            let ref_toks = fs::read_to_string(c.join(format!("next8_{len}.txt")))
                .unwrap_or_default()
                .trim()
                .split(',')
                .filter(|s| !s.is_empty())
                .filter_map(|s| s.parse::<u32>().ok())
                .collect::<Vec<_>>();
            let matched = ref_toks
                .iter()
                .zip(&gen_tokens)
                .filter(|(a, b)| a == b)
                .count();
            println!(
                "  => SUMMARY len={len}: best={best_s:.3}s ({best_tps:.1} tok/s) \
                 hetero_chunks={hetero_chunks_used} | parity vs native: cos={cos:.6} \
                 rel_l2={rel:.5} max_abs={max_abs:.4} next8_match={matched}/{}",
                ref_toks.len()
            );
        } else {
            println!(
                "  => SUMMARY len={len}: best={best_s:.3}s ({best_tps:.1} tok/s) \
                 hetero_chunks={hetero_chunks_used}"
            );
        }
    }
    Ok(())
}
