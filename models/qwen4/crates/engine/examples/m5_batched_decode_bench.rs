//! Continuous-batching decode parity & throughput benchmark (`B = 1, 2, 4, 8, 16`) for
//! `Qwen4-35B-A3B` on Apple Metal and NVIDIA CUDA.
//!
//! Verifies that stepping `B` heterogeneous prompts (with distinct prompt lengths and independent
//! PLE/GDN/QSA caches) together via `Qwen4Model::step_batched_decode` matches solo `B = 1` greedy
//! output, and prints exact step latency, per-user tok/s, and aggregate tok/s for each batch size.

use std::{ops::ControlFlow, path::PathBuf, sync::atomic::AtomicBool, time::Instant};

use anyhow::{Context, Result, bail};
use tensa_qwen4::{
    core::DenseBits,
    engine::{
        BatchedSlotSampling, BatchedTokenInput, DefaultBackend, GdnStateDtype, ModelCache,
        ModelLoadOptions, Qwen4Model, SamplingConfig,
    },
};
use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, Placement};
use tokenizers::Tokenizer;

const PROMPTS: &[&str] = &[
    "<|im_start|>user\nWrite a concise Rust function that computes Fibonacci numbers iteratively \
     with overflow checks.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nExplain the difference between TCP and UDP in three bullet \
     points.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nList five key properties of B-trees used in database storage \
     engines.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nCompare Apple Metal 4 NAX matrix units with NVIDIA Ampere Tensor Cores for \
     quantized LLM decoding.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nDescribe how Raft achieves consensus during leader election and log \
     replication.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nWrite a short Python snippet to parse a CSV file and compute column \
     averages.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nWhat are the trade-offs between LSM-trees and B+ trees for write-heavy \
     workloads?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nSummarize the causes and mitigations of HTTP/2 rapid reset denial of \
     service attacks.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nExplain how copy-on-write snapshots work in APFS and ZFS \
     filesystems.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nGive three practical tips for profiling memory bandwidth bottlenecks on \
     GPUs.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nHow does TLS 1.3 reduce handshake latency compared to TLS \
     1.2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nWrite an SQL query using window functions to rank top three sales per \
     region.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nExplain the role of rotary positional embeddings in modern transformer \
     architectures.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nWhy does continuous batching improve LLM serving throughput over static \
     batching?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nCompare mutexes, read-write locks, and lock-free atomic ring buffers in \
     Rust.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "<|im_start|>user\nOutline the steps a Linux kernel takes when handling a page \
     fault.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
];

fn prefill_and_first_token(
    model: &Qwen4Model<DefaultBackend>,
    prompt_ids: &[u32],
    max_ctx: u32,
    prime_mtp: bool,
) -> Result<(ModelCache<DefaultBackend>, u32)> {
    let mut cache = model.new_cache(max_ctx)?;
    if prime_mtp && model.has_mtp() {
        let mut first_tok = 0_u32;
        let _ = model.generate_streaming_with_cache(
            &mut cache,
            prompt_ids,
            1,
            &[],
            1,
            SamplingConfig::default(),
            None,
            |tok| {
                first_tok = tok;
                ControlFlow::Continue(())
            },
        )?;
        return Ok((cache, first_tok));
    }
    let cancel = AtomicBool::new(false);
    let n = prompt_ids.len();
    if n > 1 {
        let _ = model.prefill_only(&prompt_ids[..n - 1], &mut cache, &cancel)?;
    }
    let last_id = i32::try_from(*prompt_ids.last().unwrap_or(&0)).unwrap_or(0);
    let mut in_buf = model.ctx().alloc_buffer(4, Placement::Host)?;
    in_buf.write_slice(&[last_id])?;
    let out_buf = model.ctx().alloc_buffer(4, Placement::Host)?;
    let scratch = model.new_scratch_for_ctx(1, max_ctx)?;
    let mut batch = model.ctx().begin_concurrent_batch(false)?;
    model.encode_forward_and_argmax(
        &mut batch,
        in_buf.view(),
        1,
        &mut cache,
        &scratch,
        out_buf.view(),
        true,
    )?;
    batch.commit_and_wait()?;
    let first_tok = out_buf.read_scalar::<u32>(0)?;
    Ok((cache, first_tok))
}

#[allow(clippy::print_stdout)]
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let Some(model_dir_str) = args.get(1) else {
        bail!(
            "usage: m5_batched_decode_bench <model_dir> [tokenizer_json] [dense_bits=native] \
             [batches=1,2,4,8] [steps=128]"
        );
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
    let batch_sizes: Vec<usize> = args
        .get(4)
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .filter(|&b| b >= 1)
                .collect()
        })
        .unwrap_or_else(|| vec![1, 2, 4, 8]);
    let steps: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(128);
    let same_prompt = args.iter().any(|a| a == "--same-prompt");
    let do_profile = args.iter().any(|a| a == "--profile");
    let use_mtp = args.iter().any(|a| a == "--mtp");
    let mtp_k: usize = args
        .windows(2)
        .find_map(|w| {
            (w[0] == "--mtp-k")
                .then(|| w[1].parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(1)
        .clamp(1, 3);
    let gdn_fp16 = args.iter().any(|a| a == "--gdn-fp16");
    let gdn_int8 = args.iter().any(|a| a == "--gdn-int8");
    let temperature: f32 = args
        .windows(2)
        .find_map(|w| {
            (w[0] == "--temp")
                .then(|| w[1].parse::<f32>().ok())
                .flatten()
        })
        .unwrap_or(0.0);
    let use_overlap = args.iter().any(|a| a == "--overlap");
    let test_packed_prefill = args.iter().any(|a| a == "--packed-prefill");
    let print_sample = args.iter().any(|a| a == "--print-sample");

    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;
    let encoded_prompts: Vec<Vec<u32>> = PROMPTS
        .iter()
        .map(|p| {
            tokenizer
                .encode(*p, false)
                .map(|enc| enc.get_ids().to_vec())
                .map_err(|e| anyhow::anyhow!("{e}"))
        })
        .collect::<Result<Vec<_>>>()?;

    let t_load = Instant::now();
    let load_opts = ModelLoadOptions {
        dense_bits,
        gdn_state_dtype: if gdn_int8 {
            GdnStateDtype::Int8PerRow
        } else if gdn_fp16 {
            GdnStateDtype::Fp16
        } else {
            GdnStateDtype::Fp32
        },
        ..ModelLoadOptions::default()
    };
    let model = Qwen4Model::<DefaultBackend>::from_dir_with_load_options(&model_dir, &load_opts)
        .with_context(|| format!("failed to load model from {}", model_dir.display()))?;
    let load_secs = t_load.elapsed().as_secs_f64();
    let max_b = batch_sizes.iter().copied().max().unwrap_or(8);
    let max_ctx = u32::try_from(steps + 256)
        .unwrap_or(2048)
        .next_power_of_two()
        .max(1024);

    // Build solo B=1 reference outputs for each distinct prompt (first 16 steps for fast exact
    // parity).
    let parity_steps = steps.min(16);
    let mut refs: Vec<Vec<u32>> = Vec::with_capacity(encoded_prompts.len());
    let mut ref_ws = model.new_batched_decode_workspace(1, max_ctx)?;
    for p in &encoded_prompts {
        let (mut cache, mut cur) = prefill_and_first_token(&model, p, max_ctx, false)?;
        let mut seq = Vec::with_capacity(parity_steps + 1);
        seq.push(cur);
        let slot = [BatchedSlotSampling {
            sampling: SamplingConfig::default(),
            step_seed: 0,
            penalty_bufs: None,
            grammar_mask: None,
        }];
        for _ in 0..parity_steps {
            let mut caches_ref = [&mut cache];
            let next = model.step_batched_decode(
                &[i32::try_from(cur).unwrap_or(0)],
                &mut caches_ref,
                &slot,
                &mut ref_ws,
            )?;
            cur = next[0];
            seq.push(cur);
        }
        refs.push(seq);
    }

    println!("\n========================================================================");
    println!(
        " {} Continuous Batching Benchmark | device={} | dense_bits={} | gdn={:?} | load={:.2}s | \
         steps={}",
        DefaultBackend::NAME,
        model.device_name(),
        dense_bits,
        model.gdn_state_dtype(),
        load_secs,
        steps
    );
    println!("========================================================================");

    let mut ws = model.new_batched_decode_workspace(u32::try_from(max_b).unwrap_or(16), max_ctx)?;
    ws.set_async_prime(true);

    // Optional packed multi-prompt prefill latency + exact parity verification against solo B=1!
    if test_packed_prefill {
        let p_i32: Vec<Vec<i32>> = encoded_prompts
            .iter()
            .map(|p| p.iter().map(|&id| i32::try_from(id).unwrap_or(0)).collect())
            .collect();
        let slices: Vec<&[i32]> = p_i32.iter().map(Vec::as_slice).collect();
        let mut pcaches: Vec<ModelCache<DefaultBackend>> = (0..slices.len())
            .map(|_| model.new_cache(max_ctx))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let t_pf = Instant::now();
        let firsts = {
            let mut crefs: Vec<&mut ModelCache<DefaultBackend>> = pcaches.iter_mut().collect();
            model.prefill_batched_greedy(&slices, &mut crefs, &mut ws)?
        };
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        let first_mismatches = firsts
            .iter()
            .enumerate()
            .filter(|&(i, &tok)| refs[i].first().copied() != Some(tok))
            .count();
        println!(
            " packed_prefill (B={}, total_toks={}) | {pf_ms:.2} ms ({:.2} ms/prompt) | \
             first_tok={}",
            slices.len(),
            slices.iter().map(|s| s.len()).sum::<usize>(),
            pf_ms / (slices.len() as f64),
            if first_mismatches == 0 {
                "EXACT".to_owned()
            } else {
                format!("{first_mismatches}_DIFF")
            }
        );
    }

    // Pre-prefill base caches for each unique prompt once and clone per batch size.
    let mut base_caches: Vec<(ModelCache<DefaultBackend>, u32)> =
        Vec::with_capacity(encoded_prompts.len());
    for p in &encoded_prompts {
        base_caches.push(prefill_and_first_token(&model, p, max_ctx, use_mtp)?);
    }

    for &b in &batch_sizes {
        let mut caches: Vec<ModelCache<DefaultBackend>> = Vec::with_capacity(b);
        let mut cur_toks: Vec<i32> = Vec::with_capacity(b);
        let mut history: Vec<Vec<u32>> = Vec::with_capacity(b);
        for slot_idx in 0..b {
            let pid = if same_prompt {
                0
            } else {
                slot_idx % base_caches.len()
            };
            caches.push(model.clone_cache(&base_caches[pid].0)?);
            let first = base_caches[pid].1;
            cur_toks.push(i32::try_from(first).unwrap_or(0));
            history.push(vec![first]);
        }
        let mut sampling_cfg = SamplingConfig::default();
        if temperature > 0.0 {
            sampling_cfg.temperature = temperature;
            sampling_cfg.top_p = 0.95;
        }
        let make_slots = |step_idx: usize| -> Vec<BatchedSlotSampling<'_, DefaultBackend>> {
            (0..b)
                .map(|slot_i| BatchedSlotSampling {
                    sampling: sampling_cfg,
                    step_seed: u32::try_from(step_idx * 1009 + slot_i * 37 + 1).unwrap_or(1),
                    penalty_bufs: None,
                    grammar_mask: None,
                })
                .collect()
        };

        // Warmup 2 steps
        let mut warmup_caches: Vec<ModelCache<DefaultBackend>> = Vec::with_capacity(b);
        for slot_idx in 0..b {
            let pid = if same_prompt {
                0
            } else {
                slot_idx % base_caches.len()
            };
            warmup_caches.push(model.clone_cache(&base_caches[pid].0)?);
        }
        let mut warmup_toks = cur_toks.clone();
        let max_accept_all = vec![1024_usize; b];
        for wstep in 0..2 {
            let mut refs_mut: Vec<&mut ModelCache<DefaultBackend>> =
                warmup_caches.iter_mut().collect();
            let wslots = make_slots(wstep);
            if use_mtp && b >= 2 && mtp_k == 3 && model.can_batched_mtp_k3(&refs_mut) {
                let outcomes = model.step_batched_mtp_k3_decode_sampled(
                    &warmup_toks,
                    &[],
                    &max_accept_all,
                    Some(&wslots),
                    &mut refs_mut,
                    &mut ws,
                )?;
                for (dst, out) in warmup_toks.iter_mut().zip(outcomes.iter()) {
                    if let Some(&last) = out.tokens().last() {
                        *dst = i32::try_from(last).unwrap_or(0);
                    }
                }
            } else if use_mtp && b >= 2 && mtp_k == 2 && model.can_batched_mtp_k2(&refs_mut) {
                let outcomes = model.step_batched_mtp_k2_decode_sampled(
                    &warmup_toks,
                    &[],
                    &max_accept_all,
                    Some(&wslots),
                    &mut refs_mut,
                    &mut ws,
                )?;
                for (dst, out) in warmup_toks.iter_mut().zip(outcomes.iter()) {
                    if let Some(&last) = out.tokens().last() {
                        *dst = i32::try_from(last).unwrap_or(0);
                    }
                }
            } else if use_mtp && b >= 2 && model.can_batched_mtp(&refs_mut) {
                let outcomes = model.step_batched_mtp_decode_sampled(
                    &warmup_toks,
                    &[],
                    &max_accept_all,
                    Some(&wslots),
                    &mut refs_mut,
                    &mut ws,
                )?;
                for (dst, out) in warmup_toks.iter_mut().zip(outcomes.iter()) {
                    if let Some(&last) = out.tokens().last() {
                        *dst = i32::try_from(last).unwrap_or(0);
                    }
                }
            } else {
                let next =
                    model.step_batched_decode(&warmup_toks, &mut refs_mut, &wslots, &mut ws)?;
                for (dst, &t) in warmup_toks.iter_mut().zip(next.iter()) {
                    *dst = i32::try_from(t).unwrap_or(0);
                }
            }
        }
        drop(warmup_caches);

        ws.set_async_prime(use_overlap);
        let t0 = Instant::now();
        let mut total_emitted = 0_usize;
        let mut total_drafted = 0_usize;
        let mut total_accepted = 0_usize;
        let mut cycles = 0_usize;
        let mut active_k = 0_usize;
        if use_mtp && b >= 2 {
            while history.iter().map(Vec::len).min().unwrap_or(0) <= steps {
                let mut refs_mut: Vec<&mut ModelCache<DefaultBackend>> =
                    caches.iter_mut().collect();
                let step_slots = make_slots(cycles + 10);
                let outcomes = if mtp_k == 3 && model.can_batched_mtp_k3(&refs_mut) {
                    active_k = 3;
                    model.step_batched_mtp_k3_decode_sampled(
                        &cur_toks,
                        &[],
                        &max_accept_all,
                        Some(&step_slots),
                        &mut refs_mut,
                        &mut ws,
                    )?
                } else if mtp_k == 2 && model.can_batched_mtp_k2(&refs_mut) {
                    active_k = 2;
                    model.step_batched_mtp_k2_decode_sampled(
                        &cur_toks,
                        &[],
                        &max_accept_all,
                        Some(&step_slots),
                        &mut refs_mut,
                        &mut ws,
                    )?
                } else {
                    active_k = 1;
                    model.step_batched_mtp_decode_sampled(
                        &cur_toks,
                        &[],
                        &max_accept_all,
                        Some(&step_slots),
                        &mut refs_mut,
                        &mut ws,
                    )?
                };
                cycles += 1;
                for ((dst, hist), out) in cur_toks
                    .iter_mut()
                    .zip(history.iter_mut())
                    .zip(outcomes.iter())
                {
                    total_drafted += usize::from(out.drafted);
                    total_accepted += usize::from(out.accepted_drafts);
                    for &t in out.tokens() {
                        hist.push(t);
                        total_emitted += 1;
                        *dst = i32::try_from(t).unwrap_or(0);
                    }
                }
            }
            ws.drain_pending()?;
        } else if use_overlap && steps >= 2 {
            let mut next_buf = Vec::with_capacity(b);
            let mut pending_cur = Some({
                let mut refs_mut: Vec<&mut ModelCache<DefaultBackend>> =
                    caches.iter_mut().collect();
                let s0 = make_slots(0);
                model.submit_batched_decode_async(
                    BatchedTokenInput::Host(&cur_toks),
                    &mut refs_mut,
                    &s0,
                    &mut ws,
                )?
            });
            for step_i in 0..steps {
                let Some(cur_p) = pending_cur.take() else {
                    break;
                };
                let pending_next = if step_i + 1 < steps {
                    let mut refs_mut: Vec<&mut ModelCache<DefaultBackend>> =
                        caches.iter_mut().collect();
                    let s_next = make_slots(step_i + 1);
                    Some(model.submit_batched_decode_async(
                        BatchedTokenInput::DeviceRing(cur_p.ring_idx()),
                        &mut refs_mut,
                        &s_next,
                        &mut ws,
                    )?)
                } else {
                    None
                };
                cur_p.wait_and_read(&ws, &mut next_buf)?;
                cycles += 1;
                for ((dst, hist), &t) in cur_toks
                    .iter_mut()
                    .zip(history.iter_mut())
                    .zip(next_buf.iter())
                {
                    hist.push(t);
                    total_emitted += 1;
                    *dst = i32::try_from(t).unwrap_or(0);
                }
                pending_cur = pending_next;
            }
        } else {
            for step_i in 0..steps {
                let mut refs_mut: Vec<&mut ModelCache<DefaultBackend>> =
                    caches.iter_mut().collect();
                let step_slots = make_slots(step_i);
                let next =
                    model.step_batched_decode(&cur_toks, &mut refs_mut, &step_slots, &mut ws)?;
                cycles += 1;
                for ((dst, hist), &t) in
                    cur_toks.iter_mut().zip(history.iter_mut()).zip(next.iter())
                {
                    *dst = i32::try_from(t).unwrap_or(0);
                    hist.push(t);
                    total_emitted += 1;
                }
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let ms_per_step = elapsed * 1e3 / (cycles.max(1) as f64);
        let agg_tps = (total_emitted as f64) / elapsed;
        let per_user_tps = agg_tps / (b as f64);

        // Check parity against solo B=1 reference across all B slots (step 1 + first
        // `parity_steps`)
        let mut step1_diffs = 0usize;
        let mut mismatches = 0usize;
        for (slot_idx, hist) in history.iter().enumerate() {
            let pid = if same_prompt {
                0
            } else {
                slot_idx % refs.len()
            };
            if hist.get(1) != refs[pid].get(1) {
                step1_diffs += 1;
            }
            for step_i in 0..=parity_steps {
                if hist.get(step_i) != refs[pid].get(step_i) {
                    mismatches += 1;
                }
            }
        }
        if use_mtp && total_drafted > 0 {
            let acc_pct = 100.0 * (total_accepted as f64) / (total_drafted as f64);
            let tok_per_cyc = (total_emitted as f64) / ((cycles * b) as f64);
            println!(
                " batch={b:<2} (MTP K={active_k}) | {ms_per_step:6.2} ms/cyc | acc={acc_pct:5.1}% \
                 ({tok_per_cyc:.2} t/c) | per-user={per_user_tps:6.1} tok/s | \
                 aggregate={agg_tps:7.1} tok/s | step1={} | parity_16={}",
                if step1_diffs == 0 {
                    "EXACT".to_owned()
                } else {
                    format!("{step1_diffs}_DIFF")
                },
                if mismatches == 0 {
                    "EXACT".to_owned()
                } else {
                    format!("{mismatches}_DIFF")
                }
            );
        } else {
            println!(
                " batch={b:<2} | {ms_per_step:6.2} ms/step | per-user={per_user_tps:6.1} tok/s | \
                 aggregate={agg_tps:7.1} tok/s | step1={} | parity_16={}",
                if step1_diffs == 0 {
                    "EXACT".to_owned()
                } else {
                    format!("{step1_diffs}_DIFF")
                },
                if mismatches == 0 {
                    "EXACT".to_owned()
                } else {
                    format!("{mismatches}_DIFF")
                }
            );
        }
        if print_sample && let Some(h0) = history.first() {
            let decoded = tokenizer.decode(h0, true).unwrap_or_default();
            println!(
                "   [sample slot 0]: {}",
                decoded
                    .chars()
                    .take(240)
                    .collect::<String>()
                    .replace('\n', "\\n")
            );
        }
        if do_profile && b == max_b && b >= 2 {
            let mut refs_mut: Vec<&mut ModelCache<DefaultBackend>> = caches.iter_mut().collect();
            let breakdown = model.profile_batched_decode_breakdown(&mut refs_mut, &mut ws)?;
            println!(
                " --- Breakdown at batch={b} ({}) ---",
                if same_prompt {
                    "SamePrompt"
                } else {
                    "Distinct"
                }
            );
            for (name, ms) in breakdown {
                println!("   {name:<26}: {ms:6.2} ms");
            }
        }
    }
    println!("========================================================================\n");
    Ok(())
}
