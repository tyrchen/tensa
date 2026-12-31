//! Controlled GPU performance benchmark for Training P1 pillars:
//! 1. `BENCH_TRAIN_CUDA_GRAPH`: Eager vs Full-Step CUDA Graph (`train_step_sft_batch` with dynamic
//!    cosine LR via `use_ctrl = 3`, `us/step`, `tok/s`, speedup, MFU %, HBM BW %).
//! 2. `BENCH_TRAIN_VARLEN_PACK`: Padded vs Varlen-packed (`PackedVarlenBin`) effective token
//!    utilization & effective throughput (`eff_tok_pct`, `effective_tok_s`, speedup).
//! 3. `BENCH_TRAIN_FP8_LINEAR`: BF16 vs Mixed FP8 (`linear_fp8`, E4M3 fwd + E5M2×E4M3 bwd) linear
//!    training step latency, speedup, and gradient cosine parity.
//! 4. `BENCH_TRAIN_SHARED_BRIDGE`: Standalone unshared vs `SharedBaseModelBridge` single-process
//!    VRAM footprint (`base_mb`, `standalone_mb`, `shared_mb`, `vram_saved_mb`).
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
use tensa_core::DType;
use tensa_lm_train::{
    CausalExample, CausalLmConfig, CausalLmFamily, CausalLoraConfig, CausalLoraTrainer,
    CheckpointingMode, ContinuousBatchConfig, HardwareComputeEnvelope, SharedBaseModelBridge,
    SplitMix64, VarlenPackConfig, estimate_step_compute_telemetry,
    model::{CausalDecoderLayer, CausalLmModel, LinearWeight},
    pack_varlen_sequences,
    template::ChatTemplate,
};
use tensa_ops::{CCE_IGNORE_INDEX, PagedInferBackend, TrainBackend};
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

fn pad_example(ex: &CausalExample, target_len: usize) -> CausalExample {
    let mut input_ids = ex.input_ids.clone();
    let mut targets = ex.targets.clone();
    input_ids.resize(target_len, 0);
    targets.resize(target_len, CCE_IGNORE_INDEX);
    CausalExample { input_ids, targets }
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

fn run_bench<B: PrimBackend + TrainBackend + PagedInferBackend>(dev: Arc<B>, backend_name: &str) {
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
    let model = Arc::new(build_bench_model(Arc::clone(&dev), cfg.clone(), 42));
    let hw_env = HardwareComputeEnvelope::from_backend(dev.as_ref());

    // -----------------------------------------------------------------------
    // 1. Eager vs Full-Step CUDA Graph (`train_step_sft_batch` w/ dynamic LR)
    // -----------------------------------------------------------------------
    let step_batch: Vec<CausalExample> = [128_usize, 224, 192, 256, 160]
        .iter()
        .enumerate()
        .map(|(i, &l)| make_example(l, vocab, 100 + i as u64))
        .collect();
    let step_refs: Vec<&CausalExample> = step_batch.iter().collect();
    let active_toks: usize = step_batch.iter().map(CausalExample::seq_len).sum();
    let seg_lens: Vec<usize> = step_batch.iter().map(CausalExample::seq_len).collect();
    let inv_sup = 1.0_f32
        / (step_batch
            .iter()
            .map(CausalExample::supervised_tokens)
            .sum::<usize>()
            .max(1) as f32);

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

    // 2 warmup + capture steps
    for w in 0..2 {
        let lr = 2e-4_f32 * (1.0 - 0.05 * w as f32);
        let _ = graph_tr
            .train_step_sft_batch(&step_refs, inv_sup, lr, false)
            .expect("graph warmup");
        let _ = eager_tr
            .train_step_sft_batch(&step_refs, inv_sup, lr, false)
            .expect("eager warmup");
    }
    let _ = dev.synchronize_device();

    let n_iters = 15_usize;
    let g_before = graph_tr.step_graph_stats();
    let t_g = Instant::now();
    let mut last_bucket = active_toks;
    for i in 0..n_iters {
        let lr = 2e-4_f32 * (1.0 - (i as f32) / 100.0);
        let out = graph_tr
            .train_step_sft_batch(&step_refs, inv_sup, lr, false)
            .expect("graph step");
        last_bucket = out.bucket_tokens;
    }
    let _ = dev.synchronize_device();
    let graph_secs = t_g.elapsed().as_secs_f64();
    let g_after = graph_tr.step_graph_stats();

    let t_e = Instant::now();
    for i in 0..n_iters {
        let lr = 2e-4_f32 * (1.0 - (i as f32) / 100.0);
        let _ = eager_tr
            .train_step_sft_batch(&step_refs, inv_sup, lr, false)
            .expect("eager step");
    }
    let _ = dev.synchronize_device();
    let eager_secs = t_e.elapsed().as_secs_f64();

    let graph_us = graph_secs * 1e6 / (n_iters as f64);
    let eager_us = eager_secs * 1e6 / (n_iters as f64);
    let graph_tps = ((active_toks * n_iters) as f64) / graph_secs;
    let eager_tps = ((active_toks * n_iters) as f64) / eager_secs;
    let tel = estimate_step_compute_telemetry(
        &cfg,
        &seg_lens,
        last_bucket,
        graph_secs / (n_iters as f64),
        hw_env,
        true,
        graph_tr.trainable_param_count(),
        model.memory_bytes(),
        true,
    );
    println!(
        "BENCH_TRAIN_CUDA_GRAPH backend={backend_name} eager_us_per_step={eager_us:.1} \
         graph_us_per_step={graph_us:.1} eager_tok_s={eager_tps:.1} graph_tok_s={graph_tps:.1} \
         speedup={:.2}x graph_enabled={} captures={} replays={}/{n_iters} eff_tok_pct={:.1} \
         mfu_pct={:.2} hbm_bw_pct={:.2}",
        eager_us / graph_us.max(1e-9),
        g_after.enabled,
        g_after.captures,
        g_after.replays().saturating_sub(g_before.replays()),
        tel.effective_token_ratio * 100.0,
        tel.estimated_mfu_pct,
        tel.estimated_hbm_bw_pct,
    );

    // -----------------------------------------------------------------------
    // 2. Padded vs Varlen-Packed Throughput
    // -----------------------------------------------------------------------
    let raw_lens = [48_usize, 64, 96, 128, 72, 112, 80, 512];
    let raw_examples: Vec<CausalExample> = raw_lens
        .iter()
        .enumerate()
        .map(|(i, &l)| make_example(l, vocab, 2000 + i as u64))
        .collect();
    let active_varlen_toks: usize = raw_examples.iter().map(CausalExample::seq_len).sum();
    let pack_summary = pack_varlen_sequences(
        &raw_examples,
        VarlenPackConfig {
            pack_tokens: 1024,
            pad_token_id: 0,
            max_docs_per_pack: 0,
            pad_to_multiple: 64,
        },
    )
    .expect("pack varlen");

    let max_len = *raw_lens.iter().max().unwrap_or(&512);
    let padded_examples: Vec<CausalExample> = raw_examples
        .iter()
        .map(|ex| pad_example(ex, max_len))
        .collect();
    let padded_slots = padded_examples.len() * max_len;

    // Warmup both
    for bin in &pack_summary.bins {
        let _ = graph_tr
            .train_step_packed_bin(bin, inv_sup, 1e-4, false)
            .expect("pack warmup");
    }
    for chunk in padded_examples.chunks(2) {
        let refs: Vec<&CausalExample> = chunk.iter().collect();
        let _ = graph_tr
            .train_step_sft_batch(&refs, inv_sup, 1e-4, false)
            .expect("pad warmup");
    }
    let _ = dev.synchronize_device();

    let pack_iters = 6_usize;
    let t_pk = Instant::now();
    for _ in 0..pack_iters {
        for bin in &pack_summary.bins {
            let _ = graph_tr
                .train_step_packed_bin(bin, inv_sup, 1e-4, false)
                .expect("pack run");
        }
    }
    let _ = dev.synchronize_device();
    let packed_secs = t_pk.elapsed().as_secs_f64();

    let t_pd = Instant::now();
    for _ in 0..pack_iters {
        for chunk in padded_examples.chunks(2) {
            let refs: Vec<&CausalExample> = chunk.iter().collect();
            let _ = graph_tr
                .train_step_sft_batch(&refs, inv_sup, 1e-4, false)
                .expect("pad run");
        }
    }
    let _ = dev.synchronize_device();
    let padded_secs = t_pd.elapsed().as_secs_f64();

    let packed_eff_tps = ((active_varlen_toks * pack_iters) as f64) / packed_secs;
    let padded_eff_tps = ((active_varlen_toks * pack_iters) as f64) / padded_secs;
    let padded_eff_pct = (active_varlen_toks as f64 / padded_slots as f64) * 100.0;
    let packed_eff_pct = pack_summary.packing_efficiency * 100.0;
    println!(
        "BENCH_TRAIN_VARLEN_PACK backend={backend_name} bins={} \
         padded_eff_tok_pct={padded_eff_pct:.1} packed_eff_tok_pct={packed_eff_pct:.1} \
         padded_effective_tok_s={padded_eff_tps:.1} packed_effective_tok_s={packed_eff_tps:.1} \
         speedup={:.2}x",
        pack_summary.bins.len(),
        packed_eff_tps / padded_eff_tps.max(1e-9),
    );

    // -----------------------------------------------------------------------
    // 3. BF16 vs FP8 Linear Forward + Backward Step
    // -----------------------------------------------------------------------
    let device = Device::new(Arc::clone(&dev)).expect("Device::new");
    let (m, k, n) = (512_usize, 1024_usize, 1024_usize);
    let mut rng = SplitMix64::new(777);
    let mk_vec = |len: usize, scale: f32, r: &mut SplitMix64| -> Vec<f32> {
        (0..len)
            .map(|_| ((r.next_f64() * 2.0 - 1.0) as f32) * scale)
            .collect()
    };
    let x_t = Tensor::from_slice_f32(&device, &mk_vec(m * k, 0.5, &mut rng), [m, k])
        .expect("x")
        .to_dtype(DType::BF16)
        .expect("x bf16");
    let w_t = Tensor::from_slice_f32(&device, &mk_vec(n * k, 0.2, &mut rng), [n, k])
        .expect("w")
        .to_dtype(DType::BF16)
        .expect("w bf16");
    let g_t = Tensor::from_slice_f32(&device, &mk_vec(m * n, 0.3, &mut rng), [m, n])
        .expect("g")
        .to_dtype(DType::BF16)
        .expect("g bf16");
    let fp8_state = Fp8LinearState::new(Arc::clone(&dev), Fp8LinearConfig::default()).expect("fp8");

    // Warmup BF16 & FP8 (also calibrates delayed scales)
    let mut last_bf16_dw = Vec::new();
    let mut last_fp8_dw = Vec::new();
    for _ in 0..2 {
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
        last_bf16_dw = wv.grad().expect("dw").to_vec_f32().expect("h");

        let xf = Variable::new(x_t.clone(), true);
        let wf = Variable::new(w_t.clone(), true);
        let yf = linear_fp8(&xf, &wf, None, &fp8_state).expect("fp8");
        yf.mul(&gv)
            .expect("m")
            .sum_all()
            .expect("s")
            .backward()
            .expect("b");
        last_fp8_dw = wf.grad().expect("dw").to_vec_f32().expect("h");
    }
    let _ = dev.synchronize_device();

    let lin_iters = 10_usize;
    let t_b16 = Instant::now();
    for _ in 0..lin_iters {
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
    }
    let _ = dev.synchronize_device();
    let bf16_us = t_b16.elapsed().as_secs_f64() * 1e6 / (lin_iters as f64);

    let t_fp8 = Instant::now();
    for _ in 0..lin_iters {
        let xf = Variable::new(x_t.clone(), true);
        let wf = Variable::new(w_t.clone(), true);
        let gv = Variable::constant(g_t.clone());
        let yf = linear_fp8(&xf, &wf, None, &fp8_state).expect("fp8");
        yf.mul(&gv)
            .expect("m")
            .sum_all()
            .expect("s")
            .backward()
            .expect("b");
    }
    let _ = dev.synchronize_device();
    let fp8_us = t_fp8.elapsed().as_secs_f64() * 1e6 / (lin_iters as f64);
    let fp8_st = fp8_state.stats();
    println!(
        "BENCH_TRAIN_FP8_LINEAR backend={backend_name} shape={m}x{k}x{n} \
         bf16_us_per_step={bf16_us:.1} fp8_us_per_step={fp8_us:.1} speedup={:.2}x exec_path={:?} \
         hw_fp8_gemms={} emulated_fp8_gemms={} dw_cos_sim={:.5}",
        bf16_us / fp8_us.max(1e-9),
        fp8_state.execution_path(),
        fp8_st.hw_fp8_gemms,
        fp8_st.emulated_fp8_gemms,
        cosine_sim(&last_bf16_dw, &last_fp8_dw),
    );

    // -----------------------------------------------------------------------
    // 4. Standalone vs Shared-Weight Rollout + Train Bridge VRAM Footprint
    // -----------------------------------------------------------------------
    let bridge = SharedBaseModelBridge::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 16,
            alpha: 32.0,
            ..CausalLoraConfig::default()
        },
        ContinuousBatchConfig {
            max_num_seqs: 16,
            max_num_batched_tokens: 512,
            max_model_len: 512,
            explicit_num_blocks: Some(64),
            ..ContinuousBatchConfig::default()
        },
    )
    .expect("shared bridge");
    let bridge_rollout = bridge.into_rollout().expect("into_rollout");
    let rep = bridge_rollout.memory_report();
    let mib = 1024.0 * 1024.0;
    println!(
        "BENCH_TRAIN_SHARED_BRIDGE backend={backend_name} base_mb={:.2} standalone_mb={:.2} \
         shared_mb={:.2} vram_saved_mb={:.2} base_ptr_eq={} lora_ptr_eq={} kv_invalidations={}",
        rep.base_model_bytes as f64 / mib,
        rep.standalone_unshared_bytes as f64 / mib,
        rep.shared_total_bytes as f64 / mib,
        rep.vram_saved_bytes as f64 / mib,
        bridge_rollout.shares_base_model_identity(),
        bridge_rollout.shares_lora_buffer_identity(),
        rep.kv_invalidations,
    );
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let cuda = Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("cuda device 0"));
        run_bench(cuda, "cuda");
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
