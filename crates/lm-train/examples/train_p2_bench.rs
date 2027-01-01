//! Real-model-scale (1B-class) GPU benchmark for Training P2 pillars:
//! 1. `BENCH_TRAIN_P2_MULTIBUCKET_ACCUM`: Alternating 3-bucket packed varlen (`{128, 256, 512}`)
//!    with `grad_accum_steps = 2` (Eager vs Multi-Bucket CUDA Graph `us/step`, `tok/s`, speedup,
//!    `cached_buckets`, `bucket_hits`, `accum_graph_replays`, `invalidations`, MFU %, HBM BW %).
//! 2. `BENCH_TRAIN_P2_FP8_TENSOR_CORE`: 1B-class linear projection (`M=512, K=2048, N=2048` and MLP
//!    `N=5632`) BF16 vs Mixed FP8 (`linear_fp8`, E4M3 fwd + E5M2×E4M3 bwd) latency, TFLOP/s,
//!    speedup, execution path (`HardwareTensorCore` on `sm_89+`/`sm_120`), and `dx`/`dw` parity.
//! 3. `BENCH_TRAIN_P2_SHARED_GRPO`: Single-process `SharedGrpoTrainer` (`SharedBaseModelBridge`
//!    RolloutPhase -> TrainPhase -> KV Invalidation -> RolloutPhase) reporting cycle latency,
//!    `shared_base_vram_saved_mb`, `kv_invalidations`, `rollout_train_cycles`, and prefix hits.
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
use tensa_autograd::{Fp8LinearConfig, Fp8LinearState, Variable, linear_fp8};
use tensa_core::{Backend, DType};
use tensa_lm_train::{
    AdvantageMode, CausalExample, CausalFullConfig, CausalFullTrainer, CausalLmConfig,
    CausalLmFamily, CausalLoraConfig, CausalLoraTrainer, CheckpointingMode, ContinuousBatchConfig,
    Fp8TrainConfig, GenerativeGrpoConfig, HardwareComputeEnvelope, SamplingParams,
    SharedGrpoTrainer, SplitMix64, estimate_step_compute_telemetry,
    model::{CausalDecoderLayer, CausalLmModel, LinearWeight},
    template::ChatTemplate,
};
use tensa_ops::{PagedInferBackend, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};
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

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na <= 1e-24 || nb <= 1e-24 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn run_lm_fp8_delayed_bench<B: PrimBackend + TrainBackend>(
    dev: Arc<B>,
    backend_name: &str,
    n_layers: usize,
) {
    let hidden: usize = std::env::var("TENSA_BENCH_FP8_HIDDEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);
    let inter: usize = std::env::var("TENSA_BENCH_FP8_INTER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(hidden * 2 + hidden / 2);
    let seq_len: usize = std::env::var("TENSA_BENCH_FP8_SEQ")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let head_dim = 64_usize;
    let n_heads = (hidden / head_dim).max(2);
    let kv_heads = (n_heads / 2).max(1);
    let cfg = CausalLmConfig {
        model_type: "qwen3".to_owned(),
        family: CausalLmFamily::Qwen3,
        hidden_size: n_heads * head_dim,
        intermediate_size: inter.next_multiple_of(16),
        num_hidden_layers: n_layers.max(1),
        num_attention_heads: n_heads,
        num_key_value_heads: kv_heads,
        head_dim,
        vocab_size: 4096,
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
    let ex_a = make_example(seq_len / 2, cfg.vocab_size as u32, 801);
    let ex_b = make_example(seq_len - seq_len / 2, cfg.vocab_size as u32, 802);
    let batch: [&CausalExample; 2] = [&ex_a, &ex_b];
    let active_toks = ex_a.seq_len() + ex_b.seq_len();

    let mut bf16_tr = CausalFullTrainer::new(
        build_bench_model(Arc::clone(&dev), cfg.clone(), 42),
        CausalFullConfig {
            checkpointing: CheckpointingMode::Full,
            cuda_graph: true,
            ..CausalFullConfig::default()
        },
    )
    .expect("bf16 full trainer");

    let mut fp8_tr = CausalFullTrainer::new(
        build_bench_model(Arc::clone(&dev), cfg.clone(), 42),
        CausalFullConfig {
            checkpointing: CheckpointingMode::Full,
            cuda_graph: true,
            fp8: Fp8TrainConfig::enabled_default(),
            ..CausalFullConfig::default()
        },
    )
    .expect("fp8 full trainer");

    // Warmup delayed scaling amax history & CUDA Graph capture.
    for _ in 0..2 {
        let _ = bf16_tr
            .train_step_sft_batch(&batch, 1.0, 1e-4, false)
            .expect("bf16 warm");
        let _ = fp8_tr
            .train_step_sft_batch(&batch, 1.0, 1e-4, false)
            .expect("fp8 warm");
    }
    let _ = dev.synchronize_device();

    let steps = 5_usize;
    let t_bf16 = Instant::now();
    let mut last_bf16_nll = 0.0_f64;
    for s in 0..steps {
        let out = bf16_tr
            .train_step_sft_batch(&batch, 1.0, 1e-4, s + 1 == steps)
            .expect("bf16 step");
        if s + 1 == steps {
            last_bf16_nll = out.example_stats.iter().map(|e| e.mean_nll).sum::<f64>()
                / (out.example_stats.len().max(1) as f64);
        }
    }
    let _ = dev.synchronize_device();
    let bf16_secs = t_bf16.elapsed().as_secs_f64();

    let t_fp8 = Instant::now();
    let mut last_fp8_nll = 0.0_f64;
    for s in 0..steps {
        let out = fp8_tr
            .train_step_sft_batch(&batch, 1.0, 1e-4, s + 1 == steps)
            .expect("fp8 step");
        if s + 1 == steps {
            last_fp8_nll = out.example_stats.iter().map(|e| e.mean_nll).sum::<f64>()
                / (out.example_stats.len().max(1) as f64);
        }
    }
    let _ = dev.synchronize_device();
    let fp8_secs = t_fp8.elapsed().as_secs_f64();

    let total_toks = (active_toks * steps) as f64;
    let bf16_tps = total_toks / bf16_secs.max(1e-9);
    let fp8_tps = total_toks / fp8_secs.max(1e-9);
    let fst = fp8_tr.fp8_stats();

    println!(
        "BENCH_TRAIN_P2_LM_FP8_DELAYED_SCALING backend={backend_name} layers={} hidden={} \
         inter={} seq={seq_len} path={:?} hw_fp8_gemms={} emulated_fp8_gemms={} \
         bf16_tok_s={bf16_tps:.1} fp8_tok_s={fp8_tps:.1} speedup={:.2}x \
         bf16_nll={last_bf16_nll:.4} fp8_nll={last_fp8_nll:.4}",
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.intermediate_size,
        fst.active_path,
        fst.hw_fp8_gemms,
        fst.emulated_fp8_gemms,
        fp8_tps / bf16_tps.max(1e-9),
    );
}

fn run_bench<B: PrimBackend + TrainBackend + PagedInferBackend>(dev: Arc<B>, backend_name: &str) {
    // 1B-class dense transformer geometry (D=2048, inter=5632, L=8, H=16, KV=4, V=32000 -> ~0.5B
    // fast benchmark slice, or override layers via `TENSA_BENCH_LAYERS=16` for full ~1.1B).
    let n_layers: usize = std::env::var("TENSA_BENCH_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let run_fp8_only = std::env::var("TENSA_BENCH_FP8_ONLY")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let run_fp8 = run_fp8_only
        || std::env::var("TENSA_BENCH_FP8")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if run_fp8_only {
        run_lm_fp8_delayed_bench(dev, backend_name, n_layers);
        return;
    }
    let cfg = CausalLmConfig {
        model_type: "qwen3".to_owned(),
        family: CausalLmFamily::Qwen3,
        hidden_size: 2048,
        intermediate_size: 5632,
        num_hidden_layers: n_layers,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        head_dim: 128,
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
    let model = Arc::new(build_bench_model(Arc::clone(&dev), cfg.clone(), 42));
    let hw_env = HardwareComputeEnvelope::from_backend(dev.as_ref());

    // -----------------------------------------------------------------------
    // 1. Multi-Bucket {128, 256, 512} + GradAccum=2 (Eager vs CUDA Graph)
    // -----------------------------------------------------------------------
    let mb_128 = [make_example(56, vocab, 11), make_example(60, vocab, 12)];
    let mb_256 = [make_example(112, vocab, 21), make_example(128, vocab, 22)];
    let mb_512 = [make_example(240, vocab, 31), make_example(256, vocab, 32)];
    let r_128: Vec<&CausalExample> = mb_128.iter().collect();
    let r_256: Vec<&CausalExample> = mb_256.iter().collect();
    let r_512: Vec<&CausalExample> = mb_512.iter().collect();
    let schedule: [[&[&CausalExample]; 2]; 3] = [
        [r_128.as_slice(), r_256.as_slice()],
        [r_512.as_slice(), r_128.as_slice()],
        [r_256.as_slice(), r_512.as_slice()],
    ];

    let mut graph_tr = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 16,
            alpha: 32.0,
            checkpointing: CheckpointingMode::Full,
            cuda_graph: true,
            ..CausalLoraConfig::default()
        },
    )
    .expect("graph trainer");
    graph_tr
        .configure_step_graph_buckets(vec![128, 256, 512], 4)
        .expect("configure buckets");

    let mut eager_tr = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 16,
            alpha: 32.0,
            checkpointing: CheckpointingMode::Full,
            cuda_graph: false,
            ..CausalLoraConfig::default()
        },
    )
    .expect("eager trainer");

    // 2 full cycles (6 steps) warmup + capture across all 3 buckets
    for step in 0..6 {
        let pair = &schedule[step % schedule.len()];
        let lr = 2e-4_f32 * (1.0 - 0.02 * step as f32);
        let _ = graph_tr
            .train_step_sft_grad_accum(pair, 1.0, lr, false)
            .expect("graph warmup");
        let _ = eager_tr
            .train_step_sft_grad_accum(pair, 1.0, lr, false)
            .expect("eager warmup");
    }
    let _ = dev.synchronize_device();

    let n_steps = 9_usize;
    let g_before = graph_tr.step_graph_stats();
    let mut total_active = 0_usize;
    let mut total_bucket = 0_usize;
    let t_g = Instant::now();
    for step in 0..n_steps {
        let pair = &schedule[step % schedule.len()];
        let lr = 2e-4_f32 * (1.0 - 0.01 * step as f32);
        let out = graph_tr
            .train_step_sft_grad_accum(pair, 1.0, lr, false)
            .expect("graph step");
        total_active += out.active_tokens;
        total_bucket += out.bucket_tokens;
    }
    let _ = dev.synchronize_device();
    let graph_secs = t_g.elapsed().as_secs_f64();
    let g_after = graph_tr.step_graph_stats();

    let t_e = Instant::now();
    for step in 0..n_steps {
        let pair = &schedule[step % schedule.len()];
        let lr = 2e-4_f32 * (1.0 - 0.01 * step as f32);
        let _ = eager_tr
            .train_step_sft_grad_accum(pair, 1.0, lr, false)
            .expect("eager step");
    }
    let _ = dev.synchronize_device();
    let eager_secs = t_e.elapsed().as_secs_f64();

    let graph_us = graph_secs * 1e6 / (n_steps as f64);
    let eager_us = eager_secs * 1e6 / (n_steps as f64);
    let graph_tps = (total_active as f64) / graph_secs;
    let eager_tps = (total_active as f64) / eager_secs;
    // 1 cycle of 3 steps visits each of the 3 buckets twice (12 packed segments = 1704 active
    // toks).
    let cycle_seg_lens = [56_usize, 60, 112, 128, 240, 256, 56, 60, 112, 128, 240, 256];
    let n_cycles = (n_steps / 3).max(1);
    let tel = estimate_step_compute_telemetry(
        &cfg,
        &cycle_seg_lens,
        total_bucket / n_cycles,
        graph_secs / (n_cycles as f64),
        hw_env,
        true,
        graph_tr.trainable_param_count(),
        model.memory_bytes(),
        true,
    )
    .with_step_graph_stats(g_after);

    println!(
        "BENCH_TRAIN_P2_MULTIBUCKET_ACCUM backend={backend_name} layers={n_layers} grad_accum=2 \
         eager_us_per_step={eager_us:.1} graph_us_per_step={graph_us:.1} \
         eager_tok_s={eager_tps:.1} graph_tok_s={graph_tps:.1} speedup={:.2}x cached_buckets={} \
         bucket_hits={} bucket_misses={} accum_replays={} invalidations={} eff_tok_pct={:.1} \
         mfu_pct={:.2} hbm_bw_pct={:.2}",
        eager_us / graph_us.max(1e-9),
        tel.cached_buckets,
        g_after.bucket_hits.saturating_sub(g_before.bucket_hits),
        g_after.bucket_misses.saturating_sub(g_before.bucket_misses),
        g_after
            .accum_graph_replays
            .saturating_sub(g_before.accum_graph_replays),
        g_after.invalidations,
        tel.effective_token_ratio * 100.0,
        tel.estimated_mfu_pct,
        tel.estimated_hbm_bw_pct,
    );

    // -----------------------------------------------------------------------
    // 2. Native sm_89+/Blackwell FP8 Tensor Core vs BF16 Linear (1B-class)
    // -----------------------------------------------------------------------
    let device = Device::new(Arc::clone(&dev)).expect("device");
    for (shape_tag, m, k, n) in [
        ("proj_2048", 512_usize, 2048_usize, 2048_usize),
        ("mlp_5632", 512, 2048, 5632),
    ] {
        let mut rng = SplitMix64::new(777 + n as u64);
        let mk = |len: usize, r: &mut SplitMix64| -> Vec<f32> {
            (0..len)
                .map(|_| ((r.next_f64() * 2.0 - 1.0) * 0.5) as f32)
                .collect()
        };
        let x_v = mk(m * k, &mut rng);
        let w_v = mk(n * k, &mut rng);
        let g_v = mk(m * n, &mut rng);

        let fp8_state =
            Fp8LinearState::new(Arc::clone(&dev), Fp8LinearConfig::default()).expect("fp8 state");
        let x_t = Tensor::from_slice_f32(&device, &x_v, [m, k])
            .expect("x")
            .to_dtype(DType::BF16)
            .expect("x bf16");
        let w_t = Tensor::from_slice_f32(&device, &w_v, [n, k])
            .expect("w")
            .to_dtype(DType::BF16)
            .expect("w bf16");
        let g_t = Tensor::from_slice_f32(&device, &g_v, [m, n])
            .expect("g")
            .to_dtype(DType::BF16)
            .expect("g bf16");

        // Warmup delayed scaling + cuBLASLt heuristic plans
        for _ in 0..3 {
            let xv = Variable::new(x_t.clone(), true);
            let wv = Variable::new(w_t.clone(), true);
            let gv = Variable::constant(g_t.clone());
            let y = linear_fp8(&xv, &wv, None, &fp8_state).expect("fp8 warm");
            y.mul(&gv)
                .expect("m")
                .sum_all()
                .expect("s")
                .backward()
                .expect("b");

            let xvb = Variable::new(x_t.clone(), true);
            let wvb = Variable::new(w_t.clone(), true);
            let yb = xvb.linear(&wvb, None).expect("bf16 warm");
            yb.mul(&gv)
                .expect("m")
                .sum_all()
                .expect("s")
                .backward()
                .expect("b");
        }
        let _ = dev.synchronize_device();

        let iters = 10_usize;
        let t_bf16 = Instant::now();
        let mut ref_dx = Vec::new();
        let mut ref_dw = Vec::new();
        for i in 0..iters {
            let xv = Variable::new(x_t.clone(), true);
            let wv = Variable::new(w_t.clone(), true);
            let gv = Variable::constant(g_t.clone());
            let y = xv.linear(&wv, None).expect("bf16");
            y.mul(&gv)
                .expect("m")
                .sum_all()
                .expect("s")
                .backward()
                .expect("b");
            if i + 1 == iters {
                ref_dx = xv.grad().expect("dx").to_vec_f32().expect("dx");
                ref_dw = wv.grad().expect("dw").to_vec_f32().expect("dw");
            }
        }
        let _ = dev.synchronize_device();
        let bf16_ms = t_bf16.elapsed().as_secs_f64() * 1e3 / (iters as f64);

        let t_fp8 = Instant::now();
        let mut fp8_dx = Vec::new();
        let mut fp8_dw = Vec::new();
        for i in 0..iters {
            let xv = Variable::new(x_t.clone(), true);
            let wv = Variable::new(w_t.clone(), true);
            let gv = Variable::constant(g_t.clone());
            let y = linear_fp8(&xv, &wv, None, &fp8_state).expect("fp8");
            y.mul(&gv)
                .expect("m")
                .sum_all()
                .expect("s")
                .backward()
                .expect("b");
            if i + 1 == iters {
                fp8_dx = xv.grad().expect("dx").to_vec_f32().expect("dx");
                fp8_dw = wv.grad().expect("dw").to_vec_f32().expect("dw");
            }
        }
        let _ = dev.synchronize_device();
        let fp8_ms = t_fp8.elapsed().as_secs_f64() * 1e3 / (iters as f64);

        // 3 GEMMs (fwd + dX + dW): 6 * M * N * K FLOPs
        let total_flops = 6.0 * (m as f64) * (n as f64) * (k as f64);
        let bf16_tflops = total_flops / (bf16_ms * 1e-3) / 1e12;
        let fp8_tflops = total_flops / (fp8_ms * 1e-3) / 1e12;
        let fst = fp8_state.stats();

        println!(
            "BENCH_TRAIN_P2_FP8_TENSOR_CORE backend={backend_name} shape={shape_tag} m={m} k={k} \
             n={n} path={:?} hw_fp8_gemms={} emulated_fp8_gemms={} bf16_ms={bf16_ms:.3} \
             fp8_ms={fp8_ms:.3} speedup={:.2}x bf16_tflops={bf16_tflops:.2} \
             fp8_tflops={fp8_tflops:.2} dx_cos={:.5} dw_cos={:.5}",
            fp8_state.execution_path(),
            fst.hw_fp8_gemms,
            fst.emulated_fp8_gemms,
            bf16_ms / fp8_ms.max(1e-9),
            cosine_sim(&fp8_dx, &ref_dx),
            cosine_sim(&fp8_dw, &ref_dw),
        );
    }

    // -----------------------------------------------------------------------
    // 3. SharedBaseModelBridge Real Multi-Cycle GRPO Benchmark
    // -----------------------------------------------------------------------
    drop(graph_tr);
    drop(eager_tr);

    let mut grpo = SharedGrpoTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 16,
            alpha: 32.0,
            checkpointing: CheckpointingMode::Full,
            ..CausalLoraConfig::default()
        },
        ContinuousBatchConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 512,
            max_model_len: 256,
            enable_prefix_cache: true,
            explicit_num_blocks: Some(128),
            ..ContinuousBatchConfig::default()
        },
        GenerativeGrpoConfig {
            group_size: 4,
            kl_coef: 0.02,
            ppo_epochs: 1,
            advantage_mode: AdvantageMode::Rloo,
            sampling: SamplingParams {
                max_new_tokens: 16,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                stop_token_ids: vec![2],
            },
            seed: 42,
            ..GenerativeGrpoConfig::default()
        },
    )
    .expect("shared grpo bench");

    let p1: Vec<u32> = (0..48).map(|i| 4 + (i % 1000) as u32).collect();
    let p2: Vec<u32> = (0..48).map(|i| 100 + (i % 1000) as u32).collect();
    let prompts: [&[u32]; 2] = [&p1, &p2];

    let cycles = 3_usize;
    let t_grpo = Instant::now();
    let mut last_st = None;
    for c in 0..cycles {
        let mut r_idx = 0_usize;
        let st = grpo
            .step_batch(&prompts, 1e-4, |_pi, _comp| {
                r_idx += 1;
                if (r_idx + c).is_multiple_of(2) {
                    1.0
                } else {
                    0.0
                }
            })
            .expect("grpo bench cycle");
        last_st = Some(st);
    }
    let _ = dev.synchronize_device();
    let grpo_ms = t_grpo.elapsed().as_secs_f64() * 1e3 / (cycles as f64);
    let st = last_st.expect("last_st");
    let mb = |b: usize| (b as f64) / (1024.0 * 1024.0);
    println!(
        "BENCH_TRAIN_P2_SHARED_GRPO backend={backend_name} layers={n_layers} cycles={cycles} \
         ms_per_cycle={grpo_ms:.1} base_mb={:.1} standalone_mb={:.1} shared_mb={:.1} \
         shared_base_vram_saved_mb={:.1} kv_invalidations={} rollout_train_cycles={} \
         cached_prompt_tokens={}",
        mb(st.memory.base_model_bytes),
        mb(st.memory.standalone_unshared_bytes),
        mb(st.memory.shared_total_bytes),
        st.shared_base_vram_saved_mb,
        st.kv_invalidations,
        st.rollout_train_cycles,
        st.cached_prompt_tokens,
    );

    if run_fp8 {
        drop(grpo);
        drop(model);
        run_lm_fp8_delayed_bench(dev, backend_name, n_layers);
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    if let Ok(cuda) = tensa_cuda::CudaContext::with_ordinal(0) {
        let name = format!("cuda:{}", cuda.device_name());
        run_bench(Arc::new(cuda), &name);
        return;
    }

    #[cfg(target_os = "macos")]
    if let Ok(metal) = tensa_metal::MetalContext::new() {
        let name = format!("metal:{}", metal.device_name());
        run_bench(Arc::new(metal), &name);
        return;
    }

    run_bench(Arc::new(tensa_cpu::CpuContext::new()), "cpu");
}
