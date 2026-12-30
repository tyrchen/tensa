//! Controlled GPU performance benchmark for Training P0 optimizations:
//! 1. Single-launch varlen `cu_seqlens` FA2 + Fixed-Bucket Whole-Step CUDA Graph hit rate &
//!    speedup.
//! 2. VRAM-adaptive `CheckpointingMode` (`Full` vs `EveryK(2)` vs `Selective` vs `Off`) throughput.
//! 3. Batched `[G]` KV-cached rollout + on-GPU Top-K/Top-P sampling vs serial rollout.
//! 4. Batched DPO (`dpo_step_batch_with_ref`) throughput.
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::print_stdout,
    clippy::too_many_lines,
    clippy::unwrap_used,
    clippy::expect_used
)]

use std::{sync::Arc, time::Instant};

use half::bf16;
use tensa_lm_train::{
    CausalExample, CausalLmConfig, CausalLmFamily, CausalLoraConfig, CausalLoraTrainer,
    CausalSampler, CheckpointingMode, DpoExample, SamplingParams, SplitMix64,
    dpo_step_batch_with_ref,
    model::{CausalDecoderLayer, CausalLmModel, LinearWeight},
    template::ChatTemplate,
};
use tensa_ops::TrainBackend;
use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

fn build_bench_model<B: TrainBackend>(
    dev: Arc<B>,
    cfg: CausalLmConfig,
    seed: u64,
) -> CausalLmModel<B> {
    let ops = dev.load_train_ops().expect("load_train_ops");
    let mut rng = SplitMix64::new(seed);
    let mk_bf16 = |n: usize, scale: f64, r: &mut SplitMix64| {
        let vals: Vec<bf16> = (0..n)
            .map(|_| bf16::from_f32(((r.next_f64() * 2.0 - 1.0) * scale) as f32))
            .collect();
        dev.device_buffer_from_slice(&vals).expect("bf16 buf")
    };
    let mk_ones = |n: usize| {
        let vals = vec![bf16::from_f32(1.0); n];
        dev.device_buffer_from_slice(&vals).expect("ones buf")
    };
    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let inter = cfg.intermediate_size;
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for _ in 0..cfg.num_hidden_layers {
        layers.push(CausalDecoderLayer {
            input_layernorm: mk_ones(d),
            q_proj: LinearWeight::Bf16(mk_bf16(q_dim * d, 0.04, &mut rng)),
            q_bias: None,
            q_norm: None,
            k_proj: LinearWeight::Bf16(mk_bf16(kv_dim * d, 0.04, &mut rng)),
            k_bias: None,
            k_norm: None,
            v_proj: LinearWeight::Bf16(mk_bf16(kv_dim * d, 0.04, &mut rng)),
            v_bias: None,
            o_proj: LinearWeight::Bf16(mk_bf16(d * q_dim, 0.04, &mut rng)),
            post_attention_subnorm: None,
            post_attention_layernorm: mk_ones(d),
            gate_proj: LinearWeight::Bf16(mk_bf16(inter * d, 0.04, &mut rng)),
            up_proj: LinearWeight::Bf16(mk_bf16(inter * d, 0.04, &mut rng)),
            down_proj: LinearWeight::Bf16(mk_bf16(d * inter, 0.04, &mut rng)),
            post_feedforward_layernorm: None,
        });
    }
    let is_cuda = dev.caps().kind == tensa_core::DeviceKind::Cuda;
    CausalLmModel {
        dev: Arc::clone(&dev),
        ops,
        is_cuda,
        dummy_bias: dev
            .device_buffer_from_slice(&[bf16::ZERO; 4])
            .expect("dummy_bias"),
        embed_tokens: mk_bf16(cfg.vocab_size * d, 0.04, &mut rng),
        layers,
        final_norm: mk_ones(d),
        lm_head: Some(mk_bf16(cfg.vocab_size * d, 0.04, &mut rng)),
        config: cfg,
        tokenizer: Tokenizer::new(WordLevel::default()),
        chat_template: ChatTemplate::fallback_chatml(),
        source_dir: None,
    }
}

fn make_example(len: usize, vocab: u32, seed: u64) -> CausalExample {
    let mut rng = SplitMix64::new(seed);
    let prompt_len = (len / 4).max(2);
    let comp_len = len.saturating_sub(prompt_len).max(2);
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|_| 4 + (rng.next_u64() as u32 % (vocab - 4)))
        .collect();
    let comp: Vec<u32> = (0..comp_len)
        .map(|_| 4 + (rng.next_u64() as u32 % (vocab - 4)))
        .collect();
    CausalExample::from_prompt_completion(&prompt, &comp, 0).expect("example")
}

fn run_bench<B: TrainBackend>(dev: Arc<B>, backend_name: &str) {
    let cfg = CausalLmConfig {
        model_type: "qwen3".to_owned(),
        family: CausalLmFamily::Qwen3,
        hidden_size: 1024,
        intermediate_size: 2816,
        num_hidden_layers: 12,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        head_dim: 64,
        vocab_size: 32_000,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 2048,
        tie_word_embeddings: false,
        attention_bias: false,
        has_qk_norm: false,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };
    let vocab = cfg.vocab_size as u32;
    let model = Arc::new(build_bench_model(Arc::clone(&dev), cfg, 42));

    // Varying segment layouts all fitting in bucket 1024 (~960 active tokens).
    let varlen_layouts: [&[usize]; 5] = [
        &[120, 210, 185, 240, 205],
        &[95, 310, 145, 410],
        &[160, 160, 160, 160, 160, 160],
        &[64, 128, 256, 300, 212],
        &[480, 480],
    ];
    let varlen_batches: Vec<Vec<CausalExample>> = varlen_layouts
        .iter()
        .enumerate()
        .map(|(bi, layout)| {
            layout
                .iter()
                .enumerate()
                .map(|(si, &len)| make_example(len, vocab, 1000 + (bi * 16 + si) as u64))
                .collect()
        })
        .collect();

    // 1. Varlen packed + Whole-Step CUDA Graph vs Serial unpacked
    let mut packed_trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 16,
            alpha: 32.0,
            checkpointing: CheckpointingMode::Full,
            ..CausalLoraConfig::default()
        },
    )
    .expect("packed trainer");

    // 2 warmup/capture iterations across differing segment layouts
    for batch in varlen_batches.iter().take(2) {
        let refs: Vec<&CausalExample> = batch.iter().collect();
        let inv = 1.0
            / (batch
                .iter()
                .map(CausalExample::supervised_tokens)
                .sum::<usize>() as f32);
        packed_trainer.zero_grad().expect("zg");
        let _ = packed_trainer
            .forward_backward_sft_batch(&refs, inv)
            .expect("warmup");
    }
    let sg_before = packed_trainer.step_graph_stats();
    let n_iters = 15usize;
    let t0 = Instant::now();
    let mut total_toks = 0usize;
    for i in 0..n_iters {
        let batch = &varlen_batches[i % varlen_batches.len()];
        let refs: Vec<&CausalExample> = batch.iter().collect();
        total_toks += batch.iter().map(|e| e.input_ids.len()).sum::<usize>();
        let inv = 1.0
            / (batch
                .iter()
                .map(CausalExample::supervised_tokens)
                .sum::<usize>() as f32);
        packed_trainer.zero_grad().expect("zg");
        let _ = packed_trainer
            .forward_backward_sft_batch(&refs, inv)
            .expect("packed step");
    }
    let packed_secs = t0.elapsed().as_secs_f64();
    let packed_ms = packed_secs * 1000.0 / (n_iters as f64);
    let packed_tps = (total_toks as f64) / packed_secs;
    let sg_after = packed_trainer.step_graph_stats();
    let graph_hits = sg_after.hits.saturating_sub(sg_before.hits);

    // Compare against serial per-segment execution on the same batches
    let mut serial_trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 16,
            alpha: 32.0,
            checkpointing: CheckpointingMode::Full,
            ..CausalLoraConfig::default()
        },
    )
    .expect("serial trainer");
    for ex in &varlen_batches[0] {
        serial_trainer.zero_grad().expect("zg");
        let _ = serial_trainer
            .forward_backward_sft(ex, 0.01)
            .expect("serial warmup");
    }
    let serial_iters = 5usize;
    let t_s = Instant::now();
    let mut serial_toks = 0usize;
    for i in 0..serial_iters {
        let batch = &varlen_batches[i % varlen_batches.len()];
        let inv = 1.0
            / (batch
                .iter()
                .map(CausalExample::supervised_tokens)
                .sum::<usize>() as f32);
        serial_trainer.zero_grad().expect("zg");
        for ex in batch {
            serial_toks += ex.input_ids.len();
            let _ = serial_trainer
                .forward_backward_sft(ex, inv)
                .expect("serial step");
        }
    }
    let serial_secs = t_s.elapsed().as_secs_f64();
    let serial_ms = serial_secs * 1000.0 / (serial_iters as f64);
    let serial_tps = (serial_toks as f64) / serial_secs;

    println!(
        "BENCH_VARLEN_GRAPH backend={backend_name} packed_ms={packed_ms:.2} \
         packed_tps={packed_tps:.1} serial_ms={serial_ms:.2} serial_tps={serial_tps:.1} \
         speedup={:.2}x graph_enabled={} captures={} hits={graph_hits}/{n_iters} fallbacks={}",
        serial_ms / packed_ms.max(1e-9),
        sg_after.enabled,
        sg_after.captures,
        sg_after.fallbacks,
    );

    // 2. CheckpointingMode sweep (Full vs EveryK(2) vs Selective vs Off)
    let ckpt_batch = &varlen_batches[0];
    let ckpt_refs: Vec<&CausalExample> = ckpt_batch.iter().collect();
    let ckpt_toks: usize = ckpt_batch.iter().map(|e| e.input_ids.len()).sum();
    let ckpt_inv = 1.0
        / (ckpt_batch
            .iter()
            .map(CausalExample::supervised_tokens)
            .sum::<usize>() as f32);
    let mut full_ms = 0.0_f64;
    for (name, mode) in [
        ("full", CheckpointingMode::Full),
        ("every_k_2", CheckpointingMode::EveryK(2)),
        ("selective", CheckpointingMode::Selective),
        ("off", CheckpointingMode::Off),
    ] {
        let mut tr = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 16,
                alpha: 32.0,
                checkpointing: mode,
                ..CausalLoraConfig::default()
            },
        )
        .expect("ckpt trainer");
        for _ in 0..2 {
            tr.zero_grad().expect("zg");
            let _ = tr
                .forward_backward_sft_batch(&ckpt_refs, ckpt_inv)
                .expect("ckpt warmup");
        }
        let iters = 10usize;
        let t_c = Instant::now();
        for _ in 0..iters {
            tr.zero_grad().expect("zg");
            let _ = tr
                .forward_backward_sft_batch(&ckpt_refs, ckpt_inv)
                .expect("ckpt step");
        }
        let secs = t_c.elapsed().as_secs_f64();
        let ms = secs * 1000.0 / (iters as f64);
        let tps = ((ckpt_toks * iters) as f64) / secs;
        if name == "full" {
            full_ms = ms;
        }
        println!(
            "BENCH_CHECKPOINT mode={name} step_ms={ms:.2} tok_per_sec={tps:.1} \
             speedup_vs_full={:.2}x",
            full_ms / ms.max(1e-9),
        );
    }

    // 3. Batched [G=8] KV-cached Rollout + On-GPU Top-K/Top-P Sampling vs Serial Rollout
    let prompt_ids: Vec<u32> = (0..128).map(|i| 10 + (i as u32 % (vocab - 20))).collect();
    let sample_params = SamplingParams {
        max_new_tokens: 48,
        temperature: 0.8,
        top_k: 40,
        top_p: 0.9,
        stop_token_ids: vec![2],
    };
    let group_size = 8usize;
    let mut sampler =
        CausalSampler::allocate(dev.as_ref(), &model.config, 256).expect("allocate sampler");
    let mut rng_b = SplitMix64::new(9001);
    let _ = sampler
        .generate_rollout_group(
            &mut packed_trainer,
            &prompt_ids,
            group_size,
            &sample_params,
            true,
            &mut rng_b,
        )
        .expect("warmup group");
    let t_bg = Instant::now();
    let batched_runs = 3usize;
    let mut batched_gen_toks = 0usize;
    for _ in 0..batched_runs {
        let rollouts = sampler
            .generate_rollout_group(
                &mut packed_trainer,
                &prompt_ids,
                group_size,
                &sample_params,
                true,
                &mut rng_b,
            )
            .expect("batched group");
        batched_gen_toks += rollouts
            .iter()
            .map(|r| r.completion_ids.len())
            .sum::<usize>();
    }
    let batched_secs = t_bg.elapsed().as_secs_f64();
    let batched_ms = batched_secs * 1000.0 / (batched_runs as f64);
    let batched_tps = (batched_gen_toks as f64) / batched_secs;

    let mut rng_s = SplitMix64::new(9001);
    let t_sg = Instant::now();
    let mut serial_gen_toks = 0usize;
    for _ in 0..group_size {
        let r = sampler
            .generate_rollout(
                &mut packed_trainer,
                &prompt_ids,
                &sample_params,
                true,
                &mut rng_s,
            )
            .expect("serial rollout");
        serial_gen_toks += r.completion_ids.len();
    }
    let serial_roll_secs = t_sg.elapsed().as_secs_f64();
    let serial_roll_ms = serial_roll_secs * 1000.0;
    let serial_roll_tps = (serial_gen_toks as f64) / serial_roll_secs;
    println!(
        "BENCH_ROLLOUT_GROUP group_size={group_size} batched_ms={batched_ms:.2} \
         batched_tps={batched_tps:.1} serial_ms={serial_roll_ms:.2} \
         serial_tps={serial_roll_tps:.1} speedup={:.2}x",
        serial_roll_ms / batched_ms.max(1e-9),
    );

    // 4. Batched DPO throughput
    let dpo_examples: Vec<DpoExample> = (0..6)
        .map(|i| DpoExample {
            chosen: make_example(128, vocab, 5000 + i),
            rejected: make_example(128, vocab, 6000 + i),
        })
        .collect();
    let dpo_refs: Vec<&DpoExample> = dpo_examples.iter().collect();
    let _ = dpo_step_batch_with_ref(&mut packed_trainer, &dpo_refs, 0.1, 0.0, None)
        .expect("dpo warmup");
    let dpo_iters = 5usize;
    let t_dpo = Instant::now();
    for _ in 0..dpo_iters {
        let _ = dpo_step_batch_with_ref(&mut packed_trainer, &dpo_refs, 0.1, 0.0, None)
            .expect("dpo step");
    }
    let dpo_secs = t_dpo.elapsed().as_secs_f64();
    let dpo_ms = dpo_secs * 1000.0 / (dpo_iters as f64);
    let dpo_pairs_per_sec = ((dpo_examples.len() * dpo_iters) as f64) / dpo_secs;
    println!(
        "BENCH_DPO_BATCH pairs={} step_ms={dpo_ms:.2} pairs_per_sec={dpo_pairs_per_sec:.2}",
        dpo_examples.len(),
    );
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let cuda = Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("cuda device 0"));
        run_bench(cuda, "cuda");
        return;
    }
    #[cfg(all(not(feature = "cuda"), target_os = "macos"))]
    {
        let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        run_bench(metal, "metal");
    }
    #[cfg(all(not(feature = "cuda"), not(target_os = "macos")))]
    {
        let cpu = Arc::new(tensa_cpu::CpuContext::new());
        run_bench(cpu, "cpu");
    }
}
