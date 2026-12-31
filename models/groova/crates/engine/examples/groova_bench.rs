//! Full-dimension stage-by-stage performance benchmark for `tensa-groova` (`clade:RFC-174`).
//!
//! Supports two modes:
//! - Real checkpoint: `GROOVA_MODEL_DIR=/path/to/checkpoint cargo run --release -p tensa-groova
//!   --example groova_bench`
//! - Full-dimension synthetic Producer benchmark (exact 2.98B GroovaMusic dimensions: 28L Base LM
//!   h=1536, 8L Residual LM, 12L Encoder h=1024, 16L FlowHead DiT h=1536 × 40/20 ODE steps) across
//!   `Bf16`, `Q8`, `HybridQ4Q8`, and `Q4` with zero external downloads: `cargo run --release -p
//!   tensa-groova --example groova_bench -- --synthetic`

#![allow(clippy::print_stdout, clippy::expect_used)]

use std::time::Instant;

use tensa_groova::{
    GenerationRequest, GroovaEngine, GroovaGpu, OdeSolver, Precision,
    core::config::{AudioEncoderConfig, CfmConfig, DiTConfig, GroovaConfig, Qwen25Config},
    gpu::{PackedLinear, quant_cache::f32_slice_to_bf16_bytes},
    model::{CfmSolveOptions, FlowDiTScratch, Qwen25KvCache, Qwen25Scratch, RopeTables},
};

fn official_groova_config() -> GroovaConfig {
    GroovaConfig {
        lm_config: Qwen25Config {
            vocab_size: 151_936,
            hidden_size: 1536,
            intermediate_size: 8960,
            num_hidden_layers: 28,
            num_attention_heads: 12,
            num_key_value_heads: 2,
            head_dim: None,
            max_position_embeddings: 131_072,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            attention_bias: true,
            no_rope: false,
        },
        patch_size: 4,
        feat_dim: 64,
        residual_lm_num_layers: 8,
        residual_lm_no_rope: true,
        scalar_quantization_latent_dim: 512,
        scalar_quantization_scale: 9,
        encoder_config: AudioEncoderConfig {
            hidden_dim: 1024,
            ffn_dim: 4096,
            num_heads: 16,
            num_layers: 12,
            kv_channels: None,
        },
        dit_config: DiTConfig {
            hidden_dim: 1536,
            ffn_dim: 6144,
            num_heads: 16,
            num_layers: 16,
            kv_channels: None,
            dit_mean_mode: false,
            cond_history_patches: 4,
            cond_free_layers: 5,
            cfm_config: CfmConfig {
                history_noise_enabled: true,
                history_noise_amax: 0.5,
                history_noise_mean: vec![0.0; 64],
                history_noise_std: vec![0.22; 64],
            },
        },
        abc_enabled: true,
        abc_max_tokens: 8192,
        max_length: 2048,
        dtype: "bfloat16".to_owned(),
    }
}

fn bench_real_checkpoint(dir: &str, steps: usize, out_wav: Option<&str>) {
    for (idx, precision) in [
        Precision::HybridQ4Q8,
        Precision::Q4,
        Precision::Q8,
        Precision::Bf16,
    ]
    .into_iter()
    .enumerate()
    {
        let t_load = Instant::now();
        let engine = GroovaEngine::load(dir, precision).expect("load GroovaEngine");
        let load_s = t_load.elapsed().as_secs_f64();
        let req = GenerationRequest::builder()
            .style_prompt("Mandarin folk ballad, warm acoustic guitar, expressive vocal")
            .lyrics("[verse]\n春风吹过山坡\n[chorus]\n歌声在夜空飘荡")
            .min_len(20)
            .max_len(64)
            .inference_timesteps(steps)
            .seed(42)
            .build();
        let out = engine.generate(&req).expect("generate");
        let t = out.timings;
        let peak = out.stereo_f32[0]
            .iter()
            .chain(out.stereo_f32[1].iter())
            .fold(0.0_f32, |m, &v| m.max(v.abs()));
        let rms = (out.stereo_f32[0]
            .iter()
            .chain(out.stereo_f32[1].iter())
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (out.stereo_f32[0].len() * 2).max(1) as f64)
            .sqrt();
        println!(
            "[{precision:<22} | {steps:2} steps] load={load_s:.2}s | audio={:.2}s in {:.2}s \
             ({:.2}x RT) | prefill={:.1}ms ar={:.1}ms ({:.1}ms/patch) msvae={:.1}ms | \
             weights={:.2} GiB | peak={peak:.3} rms={rms:.3}",
            t.audio_duration_secs,
            t.total_ms / 1000.0,
            t.realtime_factor_x(),
            t.prefill_ms,
            t.ar_loop_ms,
            t.ar_loop_ms / (t.patches_generated.max(1) as f64),
            t.msvae_ms,
            engine.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        if idx == 0
            && let Some(path) = out_wav
        {
            tensa_groova::write_stereo_wav_file(path, &out.stereo_f32, true).expect("write wav");
            println!("Saved audition WAV -> {path}");
        }
    }
}

/// Benchmarks exact official FlowHead DiT (16L, h=1536, ffn=6144, B=2 CFG × S=23 = 46 tokens)
/// and Qwen2.5 Base+Residual LM (36L, h=1536, ffn=8960, 1 token) per-AR-step latency on real GPU!
fn bench_synthetic_full_dimensions() {
    let gpu = GroovaGpu::new().expect("open GPU");
    let cfg = official_groova_config();
    println!(
        "=== GroovaMusic Full-Dimension Kernel & Stage Benchmark ({}, NAX={}) ===",
        gpu.device_name(),
        gpu.supports_nax()
    );
    println!(
        "Official geometry: BaseLM 28L (h=1536, ffn=8960, GQA 12/2) + ResLM 8L + FlowHead DiT 16L \
         (h=1536, ffn=6144, B=2*S=23=46 tok)"
    );

    let h = cfg.dit_config.hidden_dim;
    let ffn_dit = cfg.dit_config.ffn_dim;
    let ffn_lm = cfg.lm_config.intermediate_size;
    let seq_dit = 23usize;
    let rows_dit = 2 * seq_dit; // 46 tokens

    // Build reusable synthetic weights for 1 DiT layer and 1 LM layer (replayed 16x and 36x to
    // measure true compute + memory-bus speed per layer without needing 12 GB host RAM).
    let w_qkv_dit = vec![0.01_f32; (3 * h) * h];
    let w_o_dit = vec![0.01_f32; h * h];
    let w_gu_dit = vec![0.01_f32; (2 * ffn_dit) * h];
    let w_dn_dit = vec![0.01_f32; h * ffn_dit];

    let q_lm = 12 * 128;
    let kv_lm = 2 * 128;
    let w_qkv_lm = vec![0.01_f32; (q_lm + 2 * kv_lm) * h];
    let w_gu_lm = vec![0.01_f32; (2 * ffn_lm) * h];
    let w_dn_lm = vec![0.01_f32; h * ffn_lm];

    let norm_w = gpu
        .buffer_from_f32_as_bf16(&vec![1.0_f32; h])
        .expect("norm");
    let rope_dit = RopeTables::build(&gpu, 64, 96, 10_000.0).expect("rope dit");
    let rope_lm = RopeTables::build(&gpu, 1024, 128, 1_000_000.0).expect("rope lm");
    let dit_scratch = FlowDiTScratch::new(&gpu, &cfg.dit_config, 64, 4, 40).expect("dit scratch");
    let lm_scratch = Qwen25Scratch::new(&gpu, &cfg.lm_config, 1).expect("lm scratch");
    let mut lm_kv = Qwen25KvCache::new(&gpu, &cfg.lm_config, 1024).expect("lm kv");
    lm_kv.set_pos(&gpu, 256).expect("set pos");

    let zero_x = f32_slice_to_bf16_bytes(&vec![0.1_f32; rows_dit * h]);
    let _ = gpu.buffer_from_bytes(&zero_x);

    for (label, lm_bits, dit_bits, ode_steps) in [
        ("BF16 / 40 steps", None, None, 39usize),
        ("Q8   / 40 steps", Some(8), Some(8), 39usize),
        ("Hyb  / 40 steps (Q4-LM+Q8-DiT)", Some(4), Some(8), 39usize),
        ("Hyb  / 20 steps (Q4-LM+Q8-DiT)", Some(4), Some(8), 19usize),
        ("Q4   / 40 steps", Some(4), Some(4), 39usize),
        ("Q4   / 20 steps", Some(4), Some(4), 19usize),
    ] {
        // Allocate all 16 distinct DiT layers and 8 distinct LM layers so weights exceed SLC and
        // measure true cold-DRAM sustained speed.
        let n_dit = 16usize;
        let n_lm = 8usize;
        let dit_layers: Vec<_> = (0..n_dit)
            .map(|_| {
                (
                    PackedLinear::from_f32(&gpu, 3 * h, h, &w_qkv_dit, None, dit_bits)
                        .expect("qkv"),
                    PackedLinear::from_f32(&gpu, h, h, &w_o_dit, None, dit_bits).expect("o"),
                    PackedLinear::from_f32(&gpu, 2 * ffn_dit, h, &w_gu_dit, None, dit_bits)
                        .expect("gu"),
                    PackedLinear::from_f32(&gpu, h, ffn_dit, &w_dn_dit, None, dit_bits)
                        .expect("dn"),
                )
            })
            .collect();
        let lm_layers: Vec<_> = (0..n_lm)
            .map(|_| {
                (
                    PackedLinear::from_f32(&gpu, q_lm + 2 * kv_lm, h, &w_qkv_lm, None, lm_bits)
                        .expect("lm qkv"),
                    PackedLinear::from_f32(&gpu, h, q_lm, &w_o_dit, None, lm_bits).expect("lm o"),
                    PackedLinear::from_f32(&gpu, 2 * ffn_lm, h, &w_gu_lm, None, lm_bits)
                        .expect("lm gu"),
                    PackedLinear::from_f32(&gpu, h, ffn_lm, &w_dn_lm, None, lm_bits)
                        .expect("lm dn"),
                )
            })
            .collect();

        // Warmup + timed 16-layer DiT pass (1 ODE step)
        let run_one_dit = || {
            let batch = gpu.begin_batch().expect("batch");
            for (l, (qkv, o, gu, dn)) in dit_layers.iter().enumerate() {
                gpu.bf16()
                    .rmsnorm_bf16(
                        &batch,
                        dit_scratch.hidden.as_slice(),
                        &norm_w,
                        dit_scratch.norm_out.as_slice(),
                        rows_dit,
                        h,
                        1e-6,
                    )
                    .expect("norm");
                qkv.forward(
                    &gpu,
                    &batch,
                    dit_scratch.norm_out.as_slice(),
                    dit_scratch.qkv.as_slice(),
                    rows_dit,
                )
                .expect("qkv");
                gpu.fused_rope_dit_sdpa_bf16(
                    &batch,
                    dit_scratch.qkv.as_slice(),
                    rope_dit.cos.as_slice(),
                    rope_dit.sin.as_slice(),
                    dit_scratch.attn_out.as_slice(),
                    2,
                    seq_dit,
                    16,
                    96,
                    if l < 5 { Some((3, 19)) } else { None },
                );
                o.forward(
                    &gpu,
                    &batch,
                    dit_scratch.attn_out.as_slice(),
                    dit_scratch.delta.as_slice(),
                    rows_dit,
                )
                .expect("o");
                gpu.bf16()
                    .add_rmsnorm_bf16(
                        &batch,
                        dit_scratch.hidden.as_slice(),
                        dit_scratch.delta.as_slice(),
                        &norm_w,
                        dit_scratch.hidden.as_slice(),
                        dit_scratch.norm_out.as_slice(),
                        1.0,
                        rows_dit,
                        h,
                        1e-6,
                    )
                    .expect("add_norm");
                gu.forward(
                    &gpu,
                    &batch,
                    dit_scratch.norm_out.as_slice(),
                    dit_scratch.gate_up.as_slice(),
                    rows_dit,
                )
                .expect("gu");
                gpu.bf16()
                    .swiglu_split_bf16(
                        &batch,
                        dit_scratch.gate_up.as_slice(),
                        dit_scratch.swiglu.as_slice(),
                        rows_dit,
                        ffn_dit,
                    )
                    .expect("swiglu");
                dn.forward(
                    &gpu,
                    &batch,
                    dit_scratch.swiglu.as_slice(),
                    dit_scratch.delta.as_slice(),
                    rows_dit,
                )
                .expect("dn");
            }
            batch.commit_and_wait().expect("wait");
        };

        // Warmup + timed 36-layer Base+Residual LM pass (1 token decode)
        let run_36l_lm = || {
            let batch = gpu.begin_batch().expect("batch");
            for l in 0..36usize {
                let (ref qkv, ref o, ref gu, ref dn) = lm_layers[l % n_lm];
                let kv_l = l % lm_kv.k_layers.len();
                gpu.bf16()
                    .rmsnorm_bf16(
                        &batch,
                        lm_scratch.hidden.as_slice(),
                        &norm_w,
                        lm_scratch.norm_out.as_slice(),
                        1,
                        h,
                        1e-6,
                    )
                    .expect("lm norm");
                qkv.forward(
                    &gpu,
                    &batch,
                    lm_scratch.norm_out.as_slice(),
                    lm_scratch.qkv.as_slice(),
                    1,
                )
                .expect("lm qkv");
                gpu.split_qkv_rope_kv_bf16(
                    &batch,
                    lm_scratch.qkv.as_slice(),
                    lm_scratch.q.as_slice(),
                    lm_kv.k_layers[kv_l].as_slice(),
                    lm_kv.v_layers[kv_l].as_slice(),
                    rope_lm.cos.as_slice(),
                    rope_lm.sin.as_slice(),
                    Some(lm_kv.dev_pos.as_slice()),
                    1,
                    1,
                    12,
                    2,
                    128,
                    0,
                    l < 28,
                    true,
                );
                gpu.sdpa_causal_gqa_bf16(
                    &batch,
                    lm_scratch.q.as_slice(),
                    lm_kv.k_layers[kv_l].as_slice(),
                    lm_kv.v_layers[kv_l].as_slice(),
                    lm_scratch.attn_out.as_slice(),
                    Some(lm_kv.dev_pos.as_slice()),
                    1,
                    12,
                    2,
                    128,
                    0,
                );
                o.forward(
                    &gpu,
                    &batch,
                    lm_scratch.attn_out.as_slice(),
                    lm_scratch.delta.as_slice(),
                    1,
                )
                .expect("lm o");
                gpu.bf16()
                    .add_rmsnorm_bf16(
                        &batch,
                        lm_scratch.hidden.as_slice(),
                        lm_scratch.delta.as_slice(),
                        &norm_w,
                        lm_scratch.hidden.as_slice(),
                        lm_scratch.norm_out.as_slice(),
                        1.0,
                        1,
                        h,
                        1e-6,
                    )
                    .expect("lm add_norm");
                gu.forward(
                    &gpu,
                    &batch,
                    lm_scratch.norm_out.as_slice(),
                    lm_scratch.gate_up.as_slice(),
                    1,
                )
                .expect("lm gu");
                gpu.bf16()
                    .swiglu_split_bf16(
                        &batch,
                        lm_scratch.gate_up.as_slice(),
                        lm_scratch.swiglu.as_slice(),
                        1,
                        ffn_lm,
                    )
                    .expect("lm swiglu");
                dn.forward(
                    &gpu,
                    &batch,
                    lm_scratch.swiglu.as_slice(),
                    lm_scratch.delta.as_slice(),
                    1,
                )
                .expect("lm dn");
            }
            batch.commit_and_wait().expect("wait");
        };

        // Warmup
        run_one_dit();
        run_36l_lm();

        let dit_iters = 5usize;
        let t0 = Instant::now();
        for _ in 0..dit_iters {
            run_one_dit();
        }
        let dit_one_ms = t0.elapsed().as_secs_f64() * 1000.0 / (dit_iters as f64);

        let lm_iters = 5usize;
        let t1 = Instant::now();
        for _ in 0..lm_iters {
            run_36l_lm();
        }
        let lm_36_ms = t1.elapsed().as_secs_f64() * 1000.0 / (lm_iters as f64);

        let total_step_ms = lm_36_ms + dit_one_ms * (ode_steps as f64);
        let x_rt = 160.0 / total_step_ms; // 1 patch = 0.16s = 160ms audio
        let song_3min_s = 180.0 / x_rt;
        let _ = CfmSolveOptions {
            n_timesteps: ode_steps + 1,
            cfg_value: 1.5,
            use_cfg_zero_star: true,
            apg_switch_ratio: 0.5,
            apg_eta: 0.0,
            apg_momentum: -0.5,
            apg_norm_threshold: 0.0,
            ode_solver: OdeSolver::Euler,
            cfg_end_ratio: 1.0,
            dit_cache_stride: 1,
        };
        println!(
            "{label:<31} | LM(36L)={lm_36_ms:5.2}ms | DiT(16L)={dit_one_ms:5.2}ms x {ode_steps:2} \
             = {:6.1}ms | patch={total_step_ms:6.1}ms | {x_rt:4.2}x RT | 3min song ≈ \
             {song_3min_s:5.1}s",
            dit_one_ms * (ode_steps as f64)
        );
    }
}

fn bench_profile_dit_breakdown() {
    let gpu = GroovaGpu::new().expect("open GPU");
    let cfg = official_groova_config();
    let h = cfg.dit_config.hidden_dim;
    let ffn_dit = cfg.dit_config.ffn_dim;
    let seq_dit = 23usize;
    let rows_dit = 2 * seq_dit; // 46 tokens

    let w_qkv = vec![0.01_f32; (3 * h) * h];
    let w_o = vec![0.01_f32; h * h];
    let w_gu = vec![0.01_f32; (2 * ffn_dit) * h];
    let w_dn = vec![0.01_f32; h * ffn_dit];
    let norm_w = gpu
        .buffer_from_f32_as_bf16(&vec![1.0_f32; h])
        .expect("norm");
    let rope_dit = RopeTables::build(&gpu, 64, 96, 10_000.0).expect("rope");
    let s = FlowDiTScratch::new(&gpu, &cfg.dit_config, 64, 4, 40).expect("scratch");

    println!(
        "=== FlowHead DiT 16L Detailed Op Breakdown ({}, NAX={}, M={rows_dit}) ===",
        gpu.device_name(),
        gpu.supports_nax()
    );
    for (label, bits) in [("BF16", None), ("Q8", Some(8)), ("Q4", Some(4))] {
        let layers: Vec<_> = (0..16usize)
            .map(|_| {
                (
                    PackedLinear::from_f32(&gpu, 3 * h, h, &w_qkv, None, bits).expect("qkv"),
                    PackedLinear::from_f32(&gpu, h, h, &w_o, None, bits).expect("o"),
                    PackedLinear::from_f32(&gpu, 2 * ffn_dit, h, &w_gu, None, bits).expect("gu"),
                    PackedLinear::from_f32(&gpu, h, ffn_dit, &w_dn, None, bits).expect("dn"),
                )
            })
            .collect();

        let time_ms = |f: &dyn Fn()| -> f64 {
            f();
            let iters = 8usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64)
        };

        let qkv_ms = time_ms(&|| {
            let b = gpu.begin_batch().expect("b");
            for (qkv, _, _, _) in &layers {
                qkv.forward(&gpu, &b, s.norm_out.as_slice(), s.qkv.as_slice(), rows_dit)
                    .expect("qkv");
            }
            b.commit_and_wait().expect("w");
        });
        let o_ms = time_ms(&|| {
            let b = gpu.begin_batch().expect("b");
            for (_, o, _, _) in &layers {
                o.forward(
                    &gpu,
                    &b,
                    s.attn_out.as_slice(),
                    s.delta.as_slice(),
                    rows_dit,
                )
                .expect("o");
            }
            b.commit_and_wait().expect("w");
        });
        let gu_ms = time_ms(&|| {
            let b = gpu.begin_batch().expect("b");
            for (_, _, gu, _) in &layers {
                gu.forward(
                    &gpu,
                    &b,
                    s.norm_out.as_slice(),
                    s.gate_up.as_slice(),
                    rows_dit,
                )
                .expect("gu");
            }
            b.commit_and_wait().expect("w");
        });
        let dn_ms = time_ms(&|| {
            let b = gpu.begin_batch().expect("b");
            for (_, _, _, dn) in &layers {
                dn.forward(&gpu, &b, s.swiglu.as_slice(), s.delta.as_slice(), rows_dit)
                    .expect("dn");
            }
            b.commit_and_wait().expect("w");
        });
        let non_gemm_ms = time_ms(&|| {
            let b = gpu.begin_batch().expect("b");
            for l in 0..16usize {
                gpu.bf16()
                    .rmsnorm_bf16(
                        &b,
                        s.hidden.as_slice(),
                        &norm_w,
                        s.norm_out.as_slice(),
                        rows_dit,
                        h,
                        1e-6,
                    )
                    .expect("norm");
                gpu.fused_rope_dit_sdpa_bf16(
                    &b,
                    s.qkv.as_slice(),
                    rope_dit.cos.as_slice(),
                    rope_dit.sin.as_slice(),
                    s.attn_out.as_slice(),
                    2,
                    seq_dit,
                    16,
                    96,
                    if l < 5 { Some((3, 19)) } else { None },
                );
                gpu.bf16()
                    .add_rmsnorm_bf16(
                        &b,
                        s.hidden.as_slice(),
                        s.delta.as_slice(),
                        &norm_w,
                        s.hidden.as_slice(),
                        s.norm_out.as_slice(),
                        1.0,
                        rows_dit,
                        h,
                        1e-6,
                    )
                    .expect("add_norm");
                gpu.bf16()
                    .swiglu_split_bf16(
                        &b,
                        s.gate_up.as_slice(),
                        s.swiglu.as_slice(),
                        rows_dit,
                        ffn_dit,
                    )
                    .expect("swiglu");
            }
            b.commit_and_wait().expect("w");
        });
        let gemm_sum = qkv_ms + o_ms + gu_ms + dn_ms;
        println!(
            "{label:<4} | qkv(46x1536x4608)={qkv_ms:5.2}ms | o(46x1536x1536)={o_ms:5.2}ms | \
             gu(46x1536x12288)={gu_ms:5.2}ms | dn(46x6144x1536)={dn_ms:5.2}ms | \
             GEMM={gemm_sum:5.2}ms | non-GEMM={non_gemm_ms:4.2}ms"
        );
    }
}

#[allow(clippy::disallowed_methods)]
fn bench_ab_fast_real(dir: &str, out_dir: &str) {
    let style = "Mandarin folk ballad, warm acoustic guitar, expressive vocal";
    let lyrics = "[verse]\n春风吹过山坡\n[chorus]\n歌声在夜空飘荡";
    let _ = std::fs::create_dir_all(out_dir);

    for (precision, configs) in [
        (
            Precision::HybridQ4Q8,
            vec![
                (
                    "hyb_euler20_base",
                    20usize,
                    OdeSolver::Euler,
                    1.0_f32,
                    1usize,
                ),
                ("hyb_euler20_cfg070", 20, OdeSolver::Euler, 0.70, 1),
                ("hyb_ab2_14", 14, OdeSolver::Ab2, 1.0, 1),
                ("hyb_ab2_14_cfg070", 14, OdeSolver::Ab2, 0.70, 1),
                ("hyb_ab2_14_cfg070_cache2", 14, OdeSolver::Ab2, 0.70, 2),
                ("hyb_euler20_cache2", 20, OdeSolver::Euler, 1.0, 2),
            ],
        ),
        (
            Precision::Q4,
            vec![
                ("q4_ab2_14_cfg070", 14, OdeSolver::Ab2, 0.70, 1),
                ("q4_ab2_12_cfg070", 12, OdeSolver::Ab2, 0.70, 1),
                ("q4_ab2_14_cfg070_cache2", 14, OdeSolver::Ab2, 0.70, 2),
            ],
        ),
    ] {
        let engine = GroovaEngine::load(dir, precision).expect("load engine");
        for (name, steps, solver, cfg_end, cache_stride) in configs {
            let req = GenerationRequest::builder()
                .style_prompt(style)
                .lyrics(lyrics)
                .min_len(20)
                .max_len(64)
                .inference_timesteps(steps)
                .ode_solver(solver)
                .cfg_end_ratio(cfg_end)
                .dit_cache_stride(cache_stride)
                .seed(42)
                .build();
            let out = engine.generate(&req).expect("generate");
            let t = out.timings;
            let peak = out.stereo_f32[0]
                .iter()
                .chain(out.stereo_f32[1].iter())
                .fold(0.0_f32, |m, &v| m.max(v.abs()));
            let rms = (out.stereo_f32[0]
                .iter()
                .chain(out.stereo_f32[1].iter())
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (out.stereo_f32[0].len() * 2).max(1) as f64)
                .sqrt();
            let wav_path = format!("{out_dir}/{name}.wav");
            tensa_groova::write_stereo_wav_file(&wav_path, &out.stereo_f32, true)
                .expect("write wav");
            println!(
                "{name:<26} | audio={:.2}s in {:.2}s ({:.2}x RT) | ar={:.1}ms ({:.1}ms/patch) \
                 msvae={:.1}ms | peak={peak:.3} rms={rms:.3}",
                t.audio_duration_secs,
                t.total_ms / 1000.0,
                t.realtime_factor_x(),
                t.ar_loop_ms,
                t.ar_loop_ms / (t.patches_generated.max(1) as f64),
                t.msvae_ms,
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--profile") {
        bench_profile_dit_breakdown();
        return;
    }
    let arg_val = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let steps = arg_val("--steps")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(20);
    let out_wav = arg_val("--out");
    let model_dir = arg_val("--model-dir").or_else(|| {
        std::env::var("GROOVA_MODEL_DIR")
            .ok()
            .filter(|s| !s.is_empty())
    });
    if let Some(ref dir) = model_dir
        && args.iter().any(|a| a == "--ab-fast")
    {
        let out_dir = out_wav.unwrap_or_else(|| "/tmp/groova_ab".to_owned());
        bench_ab_fast_real(dir, &out_dir);
        return;
    }
    if let Some(dir) = model_dir
        && !args.iter().any(|a| a == "--synthetic")
    {
        bench_real_checkpoint(&dir, steps, out_wav.as_deref());
    } else {
        bench_synthetic_full_dimensions();
    }
}
