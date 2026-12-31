//! Numerical parity verification and Apple Silicon Metal microbenchmarks for MovieRoll's
//! fused INT8 GEMM/GEMV (Metal 3 `simdgroup_matrix` + Metal 4 NAX), tiled FlashAttention-2,
//! 128-bit vectorized 3D causal VAE `im2col`, and single-batch DiT execution.
#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]

use std::{sync::Arc, time::Instant};

use tensa_movieroll::{
    backend::{AttentionPolicy, adaln_modulate, multi_head_sdpa},
    core::{config::MovieRollArchConfig, quantize_rowwise_i8, rope::CompactRopeTable},
    dit::{GpuMovieRollDit, MovieRollDit, MovieRollDitEngine, TextCondition},
    gpu::{ActiveBackend, BufferSlice, GpuLinear, MovieRollGpu},
};

fn make_gpu() -> Option<Arc<MovieRollGpu>> {
    let ctx = ActiveBackend::new().ok()?;
    Some(Arc::new(
        MovieRollGpu::from_shared(Arc::new(ctx)).unwrap_or_else(|e| panic!("gpu init: {e}")),
    ))
}

#[test]
fn test_metal_adaln_and_scalar_sdpa_match_cpu_reference() {
    let Some(gpu) = make_gpu() else {
        return;
    };
    let (rows, dim, tpf) = (4usize, 64usize, 2usize);
    let x: Vec<f32> = (0..(rows * dim))
        .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
        .collect();
    let shift: Vec<f32> = (0..(2 * dim))
        .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
        .collect();
    let scale: Vec<f32> = (0..(2 * dim))
        .map(|i| ((i % 5) as f32 - 2.0) * 0.05)
        .collect();
    let cpu_ref =
        adaln_modulate(&x, rows, dim, tpf, &shift, &scale).unwrap_or_else(|e| panic!("adaln: {e}"));
    let x_buf = gpu
        .buffer_from_f32_as_bf16(&x)
        .unwrap_or_else(|e| panic!("x: {e}"));
    let sh_buf = gpu
        .buffer_from_f32_as_bf16(&shift)
        .unwrap_or_else(|e| panic!("sh: {e}"));
    let sc_buf = gpu
        .buffer_from_f32_as_bf16(&scale)
        .unwrap_or_else(|e| panic!("sc: {e}"));
    let out_buf = gpu
        .alloc_buffer(rows * dim * 2)
        .unwrap_or_else(|e| panic!("out: {e}"));
    {
        let batch = gpu.begin_batch().unwrap_or_else(|e| panic!("batch: {e}"));
        gpu.adaln_modulate_bf16(
            &batch,
            BufferSlice::whole(&x_buf),
            BufferSlice::whole(&sh_buf),
            BufferSlice::whole(&sc_buf),
            BufferSlice::whole(&out_buf),
            rows,
            dim,
            tpf,
            1e-6,
        )
        .unwrap_or_else(|e| panic!("adaln_bf16: {e}"));
        batch
            .commit_and_wait()
            .unwrap_or_else(|e| panic!("commit: {e}"));
    }
    let gpu_out = gpu
        .read_bf16_as_f32(&out_buf, rows * dim)
        .unwrap_or_else(|e| panic!("read: {e}"));
    for (&a, &b) in cpu_ref.iter().zip(gpu_out.iter()) {
        assert!((a - b).abs() < 2e-2, "AdaLN mismatch: cpu={a}, gpu={b}");
    }

    let (q_len, k_len, heads, hd) = (6usize, 10usize, 2usize, 32usize);
    let q: Vec<f32> = (0..(q_len * heads * hd))
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.08)
        .collect();
    let k: Vec<f32> = (0..(k_len * heads * hd))
        .map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.08)
        .collect();
    let v: Vec<f32> = (0..(k_len * heads * hd))
        .map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.08)
        .collect();
    let sdpa_ref = multi_head_sdpa(&q, &k, &v, q_len, k_len, heads, hd)
        .unwrap_or_else(|e| panic!("sdpa: {e}"));
    let qb = gpu
        .buffer_from_f32_as_bf16(&q)
        .unwrap_or_else(|e| panic!("q: {e}"));
    let kb = gpu
        .buffer_from_f32_as_bf16(&k)
        .unwrap_or_else(|e| panic!("k: {e}"));
    let vb = gpu
        .buffer_from_f32_as_bf16(&v)
        .unwrap_or_else(|e| panic!("v: {e}"));
    let ob = gpu
        .alloc_buffer(q.len() * 2)
        .unwrap_or_else(|e| panic!("o: {e}"));
    {
        let batch = gpu.begin_batch().unwrap_or_else(|e| panic!("batch: {e}"));
        gpu.sdpa_bf16(
            &batch,
            BufferSlice::whole(&qb),
            BufferSlice::whole(&kb),
            BufferSlice::whole(&vb),
            BufferSlice::whole(&ob),
            q_len,
            k_len,
            heads,
            hd,
        )
        .unwrap_or_else(|e| panic!("sdpa_bf16: {e}"));
        batch
            .commit_and_wait()
            .unwrap_or_else(|e| panic!("commit: {e}"));
    }
    let sdpa_gpu = gpu
        .read_bf16_as_f32(&ob, q.len())
        .unwrap_or_else(|e| panic!("read: {e}"));
    for (&a, &b) in sdpa_ref.iter().zip(sdpa_gpu.iter()) {
        assert!((a - b).abs() < 2e-2, "SDPA mismatch: cpu={a}, gpu={b}");
    }
}

#[test]
fn test_gpu_dit_matches_cpu_dit_for_int8_adaln_and_offload() {
    let Some(gpu) = make_gpu() else {
        return;
    };
    let mut arch = MovieRollArchConfig::default();
    arch.hidden_size = 32;
    arch.heads_num = 2;
    arch.mlp_width_ratio = 2;
    arch.mm_double_blocks_depth = 4;
    arch.in_channels = 4;
    arch.out_channels = 4;
    arch.text_states_dim = 16;
    arch.rope_dim_list = [4, 6, 6];
    let mut cpu_dit =
        MovieRollDit::new_synthetic(arch.clone(), 2, true).unwrap_or_else(|e| panic!("dit: {e}"));
    cpu_dit
        .fold_adaln_in_place(8)
        .unwrap_or_else(|e| panic!("fold: {e}"));
    let gpu_dit =
        GpuMovieRollDit::from_cpu_dit(gpu, &cpu_dit, 2).unwrap_or_else(|e| panic!("gpu_dit: {e}"));
    assert!(gpu_dit.resident_vram_bytes() > 0);

    let (lh, lw) = (2usize, 2usize);
    let tpf = lh * lw;
    let rope = CompactRopeTable::new(16, lh, lw, arch.rope_dim_list, arch.rope_theta as f32)
        .unwrap_or_else(|e| panic!("rope: {e}"));
    let cpu_eng: &dyn MovieRollDitEngine = &cpu_dit;
    let gpu_eng: &dyn MovieRollDitEngine = &gpu_dit;
    let mut cpu_kv = cpu_eng
        .new_kv_state(8)
        .unwrap_or_else(|e| panic!("kv: {e}"));
    let mut gpu_kv = gpu_eng
        .new_kv_state(8)
        .unwrap_or_else(|e| panic!("kv: {e}"));

    let chunk0: Vec<f32> = (0..(2 * tpf * 4))
        .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.1)
        .collect();
    let chunk1: Vec<f32> = (0..(2 * tpf * 4))
        .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.1)
        .collect();
    for ch in [&chunk0, &chunk1] {
        cpu_eng
            .encode_clean_chunk_to_kv(ch, 2, &rope, &mut cpu_kv)
            .unwrap_or_else(|e| panic!("cpu encode: {e}"));
        gpu_eng
            .encode_clean_chunk_to_kv(ch, 2, &rope, &mut gpu_kv)
            .unwrap_or_else(|e| panic!("gpu encode: {e}"));
    }

    let win: Vec<f32> = (0..(2 * tpf * 4))
        .map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.1)
        .collect();
    let llm: Vec<f32> = (0..(4 * 16))
        .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1)
        .collect();
    let cond = TextCondition {
        llm_states: &llm,
        llm_valid_len: 4,
        byt5_states: None,
        byt5_valid_len: 0,
    };
    let cpu_vel = cpu_eng
        .denoise_window(
            &win,
            2,
            &[400.0, 800.0],
            &cond,
            &rope,
            &cpu_kv,
            AttentionPolicy::Dense,
            false,
        )
        .unwrap_or_else(|e| panic!("cpu denoise: {e}"));
    let gpu_vel = gpu_eng
        .denoise_window(
            &win,
            2,
            &[400.0, 800.0],
            &cond,
            &rope,
            &gpu_kv,
            AttentionPolicy::Dense,
            false,
        )
        .unwrap_or_else(|e| panic!("gpu denoise: {e}"));
    for (&a, &b) in cpu_vel.iter().zip(gpu_vel.iter()) {
        assert!((a - b).abs() < 3e-2, "denoise mismatch: cpu={a}, gpu={b}");
    }

    let kept = [(chunk0.as_slice(), 2usize), (chunk1.as_slice(), 2usize)];
    cpu_eng
        .recompute_kv_cache(&kept, &rope, &mut cpu_kv)
        .unwrap_or_else(|e| panic!("cpu recompute: {e}"));
    gpu_eng
        .recompute_kv_cache(&kept, &rope, &mut gpu_kv)
        .unwrap_or_else(|e| panic!("gpu recompute: {e}"));
    let cpu_vel2 = cpu_eng
        .denoise_window(
            &win,
            2,
            &[200.0, 600.0],
            &cond,
            &rope,
            &cpu_kv,
            AttentionPolicy::Dense,
            false,
        )
        .unwrap_or_else(|e| panic!("cpu denoise2: {e}"));
    let gpu_vel2 = gpu_eng
        .denoise_window(
            &win,
            2,
            &[200.0, 600.0],
            &cond,
            &rope,
            &gpu_kv,
            AttentionPolicy::Dense,
            false,
        )
        .unwrap_or_else(|e| panic!("gpu denoise2: {e}"));
    for (&a, &b) in cpu_vel2.iter().zip(gpu_vel2.iter()) {
        assert!(
            (a - b).abs() < 3e-2,
            "post-recompute mismatch: cpu={a}, gpu={b}"
        );
    }
}

#[test]
fn test_fused_int8_all_metal_tiers_match_bf16_reference() {
    let Some(gpu) = make_gpu() else {
        return;
    };
    // Exercises all 4 dispatch paths:
    // - m=1, m=4 -> mr_qmv_i8_rowwise_bf16
    // - m=11 -> mr_qmm_i8_rowwise_bf16 (Metal 3 simdgroup_matrix)
    // - m=37 -> mr_qmm_i8_rowwise_nax_bf16 (32x64x64 NAX on M5, or Metal 3 fallback)
    // - m=131 -> mr_qmm_i8_rowwise_nax_bm64_bf16 (64x64x64 NAX on M5, or Metal 3 fallback)
    // Including non-multiple-of-64 N and K tails, with and without bias.
    let cases = [
        (1usize, 64usize, 32usize, false),
        (4, 132, 70, true),
        (11, 128, 96, true),
        (37, 192, 130, false),
        (131, 256, 194, true),
        (280, 256, 194, true),
        (64, 100, 64, true),
    ];

    for (m, k, n, with_bias) in cases {
        let x: Vec<f32> = (0..(m * k))
            .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.04)
            .collect();
        let w: Vec<f32> = (0..(n * k))
            .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let bias = with_bias.then(|| {
            (0..n)
                .map(|i| (((i * 11) % 19) as f32 - 9.0) * 0.05)
                .collect::<Vec<f32>>()
        });
        let (w_i8, w_scales) =
            quantize_rowwise_i8(&w, n, k).unwrap_or_else(|e| panic!("quant: {e}"));
        let w_u8: Vec<u8> = w_i8.iter().map(|&v| v as u8).collect();

        let lin_bf16 = GpuLinear::from_f32_as_bf16(&gpu, n, k, &w, bias.as_deref())
            .unwrap_or_else(|e| panic!("bf16 linear: {e}"));
        let lin_i8 = GpuLinear::from_int8_rowwise(&gpu, n, k, &w_u8, &w_scales, bias.as_deref())
            .unwrap_or_else(|e| panic!("i8 linear: {e}"));

        let x_buf = gpu
            .buffer_from_f32_as_bf16(&x)
            .unwrap_or_else(|e| panic!("x upload: {e}"));
        let y_bf16 = gpu
            .alloc_buffer(m * n * 2)
            .unwrap_or_else(|e| panic!("y_bf16: {e}"));
        let y_i8 = gpu
            .alloc_buffer(m * n * 2)
            .unwrap_or_else(|e| panic!("y_i8: {e}"));
        {
            let batch = gpu.begin_batch().unwrap_or_else(|e| panic!("batch: {e}"));
            lin_bf16
                .forward(
                    &gpu,
                    &batch,
                    BufferSlice::whole(&x_buf),
                    BufferSlice::whole(&y_bf16),
                    m,
                )
                .unwrap_or_else(|e| panic!("bf16 fwd: {e}"));
            lin_i8
                .forward(
                    &gpu,
                    &batch,
                    BufferSlice::whole(&x_buf),
                    BufferSlice::whole(&y_i8),
                    m,
                )
                .unwrap_or_else(|e| panic!("i8 fwd: {e}"));
            batch
                .commit_and_wait()
                .unwrap_or_else(|e| panic!("commit: {e}"));
        }
        let o1 = gpu
            .read_bf16_as_f32(&y_bf16, m * n)
            .unwrap_or_else(|e| panic!("read o1: {e}"));
        let o2 = gpu
            .read_bf16_as_f32(&y_i8, m * n)
            .unwrap_or_else(|e| panic!("read o2: {e}"));
        let mut max_err = 0.0_f32;
        for (&a, &b) in o1.iter().zip(o2.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(
            max_err < 5e-2,
            "fused INT8 mismatch for m={m}, k={k}, n={n}, bias={with_bias}: max_err={max_err}"
        );
    }
}

#[test]
fn test_fa2_sdpa_and_causal_gqa_match_cpu_reference() {
    let Some(gpu) = make_gpu() else {
        return;
    };

    // 1. Full SDPA FA2 at head_dim=64 and head_dim=128 with non-multiple-of-32 q_len & k_len
    for head_dim in [64usize, 128usize] {
        let q_len = 73usize;
        let k_len = 131usize;
        let heads = 4usize;
        let q: Vec<f32> = (0..(q_len * heads * head_dim))
            .map(|i| (((i * 7 + 1) % 29) as f32 - 14.0) * 0.06)
            .collect();
        let k: Vec<f32> = (0..(k_len * heads * head_dim))
            .map(|i| (((i * 11 + 3) % 31) as f32 - 15.0) * 0.06)
            .collect();
        let v: Vec<f32> = (0..(k_len * heads * head_dim))
            .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.06)
            .collect();
        let cpu_ref = multi_head_sdpa(&q, &k, &v, q_len, k_len, heads, head_dim)
            .unwrap_or_else(|e| panic!("cpu sdpa: {e}"));

        let qb = gpu
            .buffer_from_f32_as_bf16(&q)
            .unwrap_or_else(|e| panic!("q: {e}"));
        let kb = gpu
            .buffer_from_f32_as_bf16(&k)
            .unwrap_or_else(|e| panic!("k: {e}"));
        let vb = gpu
            .buffer_from_f32_as_bf16(&v)
            .unwrap_or_else(|e| panic!("v: {e}"));
        let ob = gpu
            .alloc_buffer(q.len() * 2)
            .unwrap_or_else(|e| panic!("o: {e}"));
        {
            let batch = gpu.begin_batch().unwrap_or_else(|e| panic!("batch: {e}"));
            gpu.sdpa_bf16(
                &batch,
                BufferSlice::whole(&qb),
                BufferSlice::whole(&kb),
                BufferSlice::whole(&vb),
                BufferSlice::whole(&ob),
                q_len,
                k_len,
                heads,
                head_dim,
            )
            .unwrap_or_else(|e| panic!("sdpa_fa2: {e}"));
            batch
                .commit_and_wait()
                .unwrap_or_else(|e| panic!("commit: {e}"));
        }
        let gpu_out = gpu
            .read_bf16_as_f32(&ob, q.len())
            .unwrap_or_else(|e| panic!("read: {e}"));
        let mut max_err = 0.0_f32;
        for (&a, &b) in cpu_ref.iter().zip(gpu_out.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(
            max_err < 2e-2,
            "FA2 SDPA mismatch for head_dim={head_dim}: max_err={max_err}"
        );
    }

    // 2. Causal GQA FA2 (Qwen2.5-VL shape: q_heads=8, kv_heads=2, head_dim=128, seq_len=73)
    let seq_len = 73usize;
    let q_heads = 8usize;
    let kv_heads = 2usize;
    let head_dim = 128usize;
    let q: Vec<f32> = (0..(seq_len * q_heads * head_dim))
        .map(|i| (((i * 7 + 5) % 29) as f32 - 14.0) * 0.06)
        .collect();
    let k: Vec<f32> = (0..(seq_len * kv_heads * head_dim))
        .map(|i| (((i * 11 + 2) % 31) as f32 - 15.0) * 0.06)
        .collect();
    let v: Vec<f32> = (0..(seq_len * kv_heads * head_dim))
        .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.06)
        .collect();

    // CPU causal GQA reference
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut cpu_gqa = vec![0.0_f32; seq_len * q_heads * head_dim];
    let ratio = q_heads / kv_heads;
    for qi in 0..seq_len {
        for qh in 0..q_heads {
            let kvh = qh / ratio;
            let qb_off = (qi * q_heads + qh) * head_dim;
            let mut scores = Vec::with_capacity(qi + 1);
            let mut mx = f32::NEG_INFINITY;
            for ki in 0..=qi {
                let kb_off = (ki * kv_heads + kvh) * head_dim;
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q[qb_off + d] * k[kb_off + d];
                }
                let s = dot * scale;
                mx = mx.max(s);
                scores.push(s);
            }
            let mut sum = 0.0_f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for (ki, &p) in scores.iter().enumerate() {
                let w = p / sum;
                let vb_off = (ki * kv_heads + kvh) * head_dim;
                for d in 0..head_dim {
                    cpu_gqa[qb_off + d] += w * v[vb_off + d];
                }
            }
        }
    }

    let qb = gpu
        .buffer_from_f32_as_bf16(&q)
        .unwrap_or_else(|e| panic!("q: {e}"));
    let kb = gpu
        .buffer_from_f32_as_bf16(&k)
        .unwrap_or_else(|e| panic!("k: {e}"));
    let vb = gpu
        .buffer_from_f32_as_bf16(&v)
        .unwrap_or_else(|e| panic!("v: {e}"));
    let ob = gpu
        .alloc_buffer(q.len() * 2)
        .unwrap_or_else(|e| panic!("o: {e}"));
    {
        let batch = gpu.begin_batch().unwrap_or_else(|e| panic!("batch: {e}"));
        gpu.causal_gqa_bf16(
            &batch,
            BufferSlice::whole(&qb),
            BufferSlice::whole(&kb),
            BufferSlice::whole(&vb),
            BufferSlice::whole(&ob),
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
        )
        .unwrap_or_else(|e| panic!("causal_gqa_fa2: {e}"));
        batch
            .commit_and_wait()
            .unwrap_or_else(|e| panic!("commit: {e}"));
    }
    let gpu_gqa = gpu
        .read_bf16_as_f32(&ob, q.len())
        .unwrap_or_else(|e| panic!("read: {e}"));
    let mut max_err = 0.0_f32;
    for (&a, &b) in cpu_gqa.iter().zip(gpu_gqa.iter()) {
        max_err = max_err.max((a - b).abs());
    }
    assert!(max_err < 2e-2, "Causal GQA FA2 mismatch: max_err={max_err}");
}

#[test]
fn test_metal_sparge_nax_matches_dense_and_prunes_blocks() {
    let Some(gpu) = make_gpu() else {
        return;
    };
    if !gpu.supports_metal4_nax() {
        return;
    }
    let (q_len, k_len, heads, hd) = (320usize, 640usize, 4usize, 128usize);
    let q: Vec<f32> = (0..(q_len * heads * hd))
        .map(|i| (((i * 7 + 1) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let k: Vec<f32> = (0..(k_len * heads * hd))
        .map(|i| (((i * 11 + 3) % 31) as f32 - 15.0) * 0.05)
        .collect();
    let v: Vec<f32> = (0..(k_len * heads * hd))
        .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.05)
        .collect();

    let qb = gpu.buffer_from_f32_as_bf16(&q).unwrap();
    let kb = gpu.buffer_from_f32_as_bf16(&k).unwrap();
    let vb = gpu.buffer_from_f32_as_bf16(&v).unwrap();
    let o_dense = gpu.alloc_buffer(q.len() * 2).unwrap();
    let o_sparge_full = gpu.alloc_buffer(q.len() * 2).unwrap();
    let o_sparge_25 = gpu.alloc_buffer(q.len() * 2).unwrap();

    {
        let batch = gpu.begin_batch().unwrap();
        gpu.sdpa_bf16(
            &batch,
            BufferSlice::whole(&qb),
            BufferSlice::whole(&kb),
            BufferSlice::whole(&vb),
            BufferSlice::whole(&o_dense),
            q_len,
            k_len,
            heads,
            hd,
        )
        .unwrap();
        // `topk = 0.998` keeps all 10 K-blocks via the sparse kernel path -> must match dense!
        let used_full = gpu
            .try_sdpa_sparge_d128_metal(
                &batch,
                BufferSlice::whole(&qb),
                BufferSlice::whole(&kb),
                BufferSlice::whole(&vb),
                BufferSlice::whole(&o_sparge_full),
                q_len,
                k_len,
                k_len - 32,
                192,
                64,
                heads,
                hd,
                0.998,
            )
            .unwrap();
        assert!(used_full, "expected NAX Sparge path to run at topk=0.998");
        let used_25 = gpu
            .try_sdpa_sparge_d128_metal(
                &batch,
                BufferSlice::whole(&qb),
                BufferSlice::whole(&kb),
                BufferSlice::whole(&vb),
                BufferSlice::whole(&o_sparge_25),
                q_len,
                k_len,
                k_len - 32,
                192,
                64,
                heads,
                hd,
                0.25,
            )
            .unwrap();
        assert!(used_25, "expected NAX Sparge path to run at topk=0.25");
        batch.commit_and_wait().unwrap();
    }

    let d_out = gpu.read_bf16_as_f32(&o_dense, q.len()).unwrap();
    let f_out = gpu.read_bf16_as_f32(&o_sparge_full, q.len()).unwrap();
    let s_out = gpu.read_bf16_as_f32(&o_sparge_25, q.len()).unwrap();
    let mut max_err = 0.0_f32;
    for (&a, &b) in d_out.iter().zip(f_out.iter()) {
        max_err = max_err.max((a - b).abs());
    }
    assert!(
        max_err < 1e-2,
        "Sparge full-keep mismatch vs dense NAX FA2: max_err={max_err}"
    );
    assert!(
        s_out.iter().all(|v| v.is_finite()),
        "Sparge topk=0.25 produced non-finite values"
    );
}

#[test]
fn test_metal_vae_nax_conv3d_attn_and_out3_match_reference() {
    let Some(gpu) = make_gpu() else {
        return;
    };
    if !gpu.supports_metal4_nax() {
        return;
    }

    // 1. Direct NAX 3x3x3 Causal Conv3D vs im2col + linear_bf16 + residual (with non-aligned
    //    H,W,C_out)
    let (t_in, h_in, w_in, c_in, c_out, cache_t) =
        (3usize, 7usize, 19usize, 64usize, 70usize, 2usize);
    let rows = t_in * h_in * w_in;
    let x: Vec<f32> = (0..(rows * c_in))
        .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let cache: Vec<f32> = (0..(cache_t * h_in * w_in * c_in))
        .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.05)
        .collect();
    let w: Vec<f32> = (0..(c_out * 27 * c_in))
        .map(|i| (((i * 13 + 1) % 31) as f32 - 15.0) * 0.015)
        .collect();
    let bias: Vec<f32> = (0..c_out)
        .map(|i| (((i * 5) % 17) as f32 - 8.0) * 0.03)
        .collect();
    let res: Vec<f32> = (0..(rows * c_out))
        .map(|i| (((i * 3 + 7) % 19) as f32 - 9.0) * 0.04)
        .collect();

    let xb = gpu.buffer_from_f32_as_bf16(&x).unwrap();
    let cb = gpu.buffer_from_f32_as_bf16(&cache).unwrap();
    let rb = gpu.buffer_from_f32_as_bf16(&res).unwrap();
    let lin = GpuLinear::from_f32_as_bf16(&gpu, c_out, 27 * c_in, &w, Some(&bias)).unwrap();
    let cols = gpu.alloc_buffer(rows * 27 * c_in * 2).unwrap();
    let out_ref = gpu.alloc_buffer(rows * c_out * 2).unwrap();
    let out_nax = gpu.alloc_buffer(rows * c_out * 2).unwrap();
    {
        let batch = gpu.begin_batch().unwrap();
        gpu.vae_im2col_causal_3d_bf16(
            &batch,
            BufferSlice::whole(&xb),
            Some(BufferSlice::whole(&cb)),
            BufferSlice::whole(&cols),
            t_in,
            h_in,
            w_in,
            c_in,
            cache_t,
            0,
            rows,
        )
        .unwrap();
        lin.forward(
            &gpu,
            &batch,
            BufferSlice::whole(&cols),
            BufferSlice::whole(&out_ref),
            rows,
        )
        .unwrap();
        gpu.add_bf16(
            &batch,
            BufferSlice::whole(&out_ref),
            BufferSlice::whole(&rb),
            BufferSlice::whole(&out_ref),
            rows * c_out,
        )
        .unwrap();
        let used_nax = gpu
            .try_vae_conv3d_nax_metal(
                &batch,
                BufferSlice::whole(&xb),
                Some(BufferSlice::whole(&cb)),
                &lin,
                Some(BufferSlice::whole(&rb)),
                BufferSlice::whole(&out_nax),
                t_in,
                h_in,
                w_in,
                c_in,
                c_out,
                cache_t,
            )
            .unwrap();
        assert!(used_nax, "expected direct NAX Conv3D to execute");
        batch.commit_and_wait().unwrap();
    }
    let r_vec = gpu.read_bf16_as_f32(&out_ref, rows * c_out).unwrap();
    let n_vec = gpu.read_bf16_as_f32(&out_nax, rows * c_out).unwrap();
    let mut conv_err = 0.0_f32;
    for (&a, &b) in r_vec.iter().zip(n_vec.iter()) {
        conv_err = conv_err.max((a - b).abs());
    }
    assert!(
        conv_err < 3e-2,
        "Direct NAX Conv3D mismatch vs im2col+GEMM: max_err={conv_err}"
    );

    // 2. Metal 4 NAX VAE mid.attn_1 vs scalar vae_causal_attn_bf16
    let (t_q, t_k, hw, c_dim) = (3usize, 5usize, 20usize, 128usize);
    let q_v: Vec<f32> = (0..(t_q * hw * c_dim))
        .map(|i| (((i * 7 + 1) % 29) as f32 - 14.0) * 0.04)
        .collect();
    let k_v: Vec<f32> = (0..(t_k * hw * c_dim))
        .map(|i| (((i * 11 + 3) % 31) as f32 - 15.0) * 0.04)
        .collect();
    let v_v: Vec<f32> = (0..(t_k * hw * c_dim))
        .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.04)
        .collect();
    let qb = gpu.buffer_from_f32_as_bf16(&q_v).unwrap();
    let kb = gpu.buffer_from_f32_as_bf16(&k_v).unwrap();
    let vb = gpu.buffer_from_f32_as_bf16(&v_v).unwrap();
    let scores = gpu
        .alloc_buffer(hw * (t_k * hw).next_multiple_of(8) * 2)
        .unwrap();
    let o_scalar = gpu.alloc_buffer(q_v.len() * 2).unwrap();
    let o_nax = gpu.alloc_buffer(q_v.len() * 2).unwrap();
    {
        let batch = gpu.begin_batch().unwrap();
        gpu.vae_causal_attn_bf16(
            &batch,
            BufferSlice::whole(&qb),
            BufferSlice::whole(&kb),
            BufferSlice::whole(&vb),
            BufferSlice::whole(&o_scalar),
            t_q,
            t_k,
            hw,
            c_dim,
        )
        .unwrap();
        let used = gpu
            .try_vae_causal_attn_nax_metal(
                &batch,
                BufferSlice::whole(&qb),
                BufferSlice::whole(&kb),
                BufferSlice::whole(&vb),
                BufferSlice::whole(&o_nax),
                &scores,
                t_q,
                t_k,
                hw,
                c_dim,
            )
            .unwrap();
        assert!(used, "expected NAX VAE causal attn to execute");
        batch.commit_and_wait().unwrap();
    }
    let a_sc = gpu.read_bf16_as_f32(&o_scalar, q_v.len()).unwrap();
    let a_nx = gpu.read_bf16_as_f32(&o_nax, q_v.len()).unwrap();
    let mut attn_err = 0.0_f32;
    for (&a, &b) in a_sc.iter().zip(a_nx.iter()) {
        attn_err = attn_err.max((a - b).abs());
    }
    assert!(
        attn_err < 2e-2,
        "NAX VAE mid.attn_1 mismatch vs scalar: max_err={attn_err}"
    );

    // 3. Direct fused conv_out (c_in -> 3) -> RGB24 u8 vs im2col + GEMM + bf16_to_rgb24_u8
    let w3: Vec<f32> = (0..(3 * 27 * c_in))
        .map(|i| (((i * 17 + 2) % 29) as f32 - 14.0) * 0.01)
        .collect();
    let b3 = vec![0.05_f32, -0.02, 0.03];
    let lin3 = GpuLinear::from_f32_as_bf16(&gpu, 3, 27 * c_in, &w3, Some(&b3)).unwrap();
    let rgb_bf16 = gpu.alloc_buffer(rows * 3 * 2).unwrap();
    let rgb_ref = gpu.alloc_buffer(rows * 3).unwrap();
    let rgb_fused = gpu.alloc_buffer(rows * 3).unwrap();
    {
        let batch = gpu.begin_batch().unwrap();
        lin3.forward(
            &gpu,
            &batch,
            BufferSlice::whole(&cols),
            BufferSlice::whole(&rgb_bf16),
            rows,
        )
        .unwrap();
        gpu.bf16_to_rgb24_u8(
            &batch,
            BufferSlice::whole(&rgb_bf16),
            BufferSlice::whole(&rgb_ref),
            rows * 3,
        )
        .unwrap();
        let used = gpu
            .try_vae_conv3d_out3_rgb24_u8(
                &batch,
                BufferSlice::whole(&xb),
                Some(BufferSlice::whole(&cb)),
                &lin3,
                BufferSlice::whole(&rgb_fused),
                t_in,
                h_in,
                w_in,
                c_in,
                cache_t,
            )
            .unwrap();
        assert!(used, "expected fused conv_out->RGB24 kernel to execute");
        batch.commit_and_wait().unwrap();
    }
    let u_ref = gpu.read_u8(&rgb_ref, rows * 3).unwrap();
    let u_fus = gpu.read_u8(&rgb_fused, rows * 3).unwrap();
    let mut max_u8_diff = 0i32;
    for (&a, &b) in u_ref.iter().zip(u_fus.iter()) {
        max_u8_diff = max_u8_diff.max((i32::from(a) - i32::from(b)).abs());
    }
    assert!(
        max_u8_diff <= 2,
        "fused conv_out->RGB24 mismatch vs reference: max_u8_diff={max_u8_diff}"
    );
}

#[test]
fn test_vae_im2col_vec8_matches_exact_causal_3d_reference() {
    let Some(gpu) = make_gpu() else {
        return;
    };
    let (t_in, h_in, w_in, c_in, cache_t) = (3usize, 4usize, 5usize, 32usize, 2usize);
    let x: Vec<f32> = (0..(t_in * h_in * w_in * c_in))
        .map(|i| ((i * 7 % 251) as f32) * 0.01)
        .collect();
    let cache: Vec<f32> = (0..(cache_t * h_in * w_in * c_in))
        .map(|i| ((i * 11 % 239) as f32) * 0.01)
        .collect();
    let total_rows = t_in * h_in * w_in;

    let xb = gpu
        .buffer_from_f32_as_bf16(&x)
        .unwrap_or_else(|e| panic!("x: {e}"));
    let cb = gpu
        .buffer_from_f32_as_bf16(&cache)
        .unwrap_or_else(|e| panic!("c: {e}"));
    let cols_vec8 = gpu
        .alloc_buffer(total_rows * 27 * c_in * 2)
        .unwrap_or_else(|e| panic!("cols: {e}"));
    {
        let batch = gpu.begin_batch().unwrap_or_else(|e| panic!("batch: {e}"));
        gpu.vae_im2col_causal_3d_bf16(
            &batch,
            BufferSlice::whole(&xb),
            Some(BufferSlice::whole(&cb)),
            BufferSlice::whole(&cols_vec8),
            t_in,
            h_in,
            w_in,
            c_in,
            cache_t,
            0,
            total_rows,
        )
        .unwrap_or_else(|e| panic!("im2col vec8: {e}"));
        batch
            .commit_and_wait()
            .unwrap_or_else(|e| panic!("commit: {e}"));
    }
    let x_q = gpu
        .read_bf16_as_f32(&xb, x.len())
        .unwrap_or_else(|e| panic!("read x: {e}"));
    let c_q = gpu
        .read_bf16_as_f32(&cb, cache.len())
        .unwrap_or_else(|e| panic!("read c: {e}"));
    let out = gpu
        .read_bf16_as_f32(&cols_vec8, total_rows * 27 * c_in)
        .unwrap_or_else(|e| panic!("read out: {e}"));

    for ot in 0..t_in {
        for oh in 0..h_in {
            for ow in 0..w_in {
                let row = (ot * h_in + oh) * w_in + ow;
                for kt in 0..3usize {
                    for kh in 0..3usize {
                        for kw in 0..3usize {
                            let k_idx = (kt * 3 + kh) * 3 + kw;
                            let ih = (oh as isize + kh as isize - 1).clamp(0, (h_in - 1) as isize)
                                as usize;
                            let iw = (ow as isize + kw as isize - 1).clamp(0, (w_in - 1) as isize)
                                as usize;
                            let it = ot as isize + kt as isize - 2;
                            for c in 0..c_in {
                                let expected = if it < 0 {
                                    let ct = (cache_t as isize + it)
                                        .clamp(0, (cache_t - 1) as isize)
                                        as usize;
                                    c_q[((ct * h_in + ih) * w_in + iw) * c_in + c]
                                } else {
                                    let ut = (it as usize).min(t_in - 1);
                                    x_q[((ut * h_in + ih) * w_in + iw) * c_in + c]
                                };
                                let got = out[(row * 27 + k_idx) * c_in + c];
                                assert_eq!(
                                    got.to_bits(),
                                    expected.to_bits(),
                                    "vec8 im2col mismatch at row={row}, k={k_idx}, c={c}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "Run with `cargo test --release -p tensa-movieroll --test metal_opt_parity_and_bench \
            bench_metal_optimizations -- --ignored --nocapture`"]
fn bench_metal_optimizations() {
    let Some(gpu) = make_gpu() else {
        return;
    };
    println!(
        "\n=== MovieRoll Apple Silicon Metal Extreme Benchmark ({}) ===",
        gpu.device_name()
    );

    // 1. Auto-routed INT8 GEMM (2-pass NAX at M>=256, fused at M<256) at 240p & 480p shapes
    for (label, m, k, n, iters) in [
        (
            "DiT MLP fc1 [1620, 2048] x [8192, 2048]^T",
            1620usize,
            2048usize,
            8192usize,
            20usize,
        ),
        (
            "DiT Q/K/V   [1620, 2048] x [2048, 2048]^T",
            1620usize,
            2048usize,
            2048usize,
            20usize,
        ),
        (
            "480p 4-step MLP fc1 [25920, 2048] x [8192, 2048]^T",
            25_920usize,
            2048usize,
            8192usize,
            3usize,
        ),
    ] {
        let x = gpu.alloc_zeroed_buffer(m * k * 2).unwrap();
        let y = gpu.alloc_buffer(m * n * 2).unwrap();
        let lin_i8 =
            GpuLinear::from_int8_rowwise(&gpu, n, k, &vec![1u8; n * k], &vec![0.01_f32; n], None)
                .unwrap();

        for _ in 0..2 {
            let b = gpu.begin_batch().unwrap();
            lin_i8
                .forward(&gpu, &b, BufferSlice::whole(&x), BufferSlice::whole(&y), m)
                .unwrap();
            b.commit_and_wait().unwrap();
        }
        let t0 = Instant::now();
        {
            let b = gpu.begin_batch().unwrap();
            for _ in 0..iters {
                lin_i8
                    .forward(&gpu, &b, BufferSlice::whole(&x), BufferSlice::whole(&y), m)
                    .unwrap();
            }
            b.commit_and_wait().unwrap();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let tflops = (2.0 * (m as f64) * (n as f64) * (k as f64)) / (ms * 1e-3) / 1e12;
        println!("[INT8 GEMM] {label}: {ms:.2} ms ({tflops:.2} TFLOP/s)");
    }

    // 2. Upgraded Metal 4 NAX FlashAttention-2 (BK=64, exp2) Dense vs SpargeAttn (topk=0.20, 0.18)
    for (label, q_len, k_len, past, tpf, iters) in [
        (
            "240p [q=1620, k=4860]",
            1620usize,
            4860usize,
            3240usize,
            405usize,
            10usize,
        ),
        (
            "480p 1-chunk [q=6480, k=19440]",
            6480usize,
            19_440usize,
            12_960usize,
            1620usize,
            3usize,
        ),
        (
            "480p 4-step steady [q=25920, k=42120]",
            25_920usize,
            42_120usize,
            16_200usize,
            1620usize,
            1usize,
        ),
    ] {
        let (heads, head_dim) = (16usize, 128usize);
        // Use non-constant pattern so SpargeAttn exercises real Top-K score discrimination.
        let q_init: Vec<u16> = (0..(q_len * heads * head_dim))
            .map(|i| half::bf16::from_f32((((i * 7 + 3) % 31) as f32 - 15.0) * 0.04).to_bits())
            .collect();
        let k_init: Vec<u16> = (0..(k_len * heads * head_dim))
            .map(|i| half::bf16::from_f32((((i * 11 + 5) % 29) as f32 - 14.0) * 0.04).to_bits())
            .collect();
        let qb = gpu.buffer_from_slice(&q_init).unwrap();
        let kb = gpu.buffer_from_slice(&k_init).unwrap();
        let vb = gpu
            .alloc_zeroed_buffer(k_len * heads * head_dim * 2)
            .unwrap();
        let ob = gpu.alloc_buffer(q_len * heads * head_dim * 2).unwrap();
        // Warmup
        {
            let b = gpu.begin_batch().unwrap();
            gpu.sdpa_bf16(
                &b,
                BufferSlice::whole(&qb),
                BufferSlice::whole(&kb),
                BufferSlice::whole(&vb),
                BufferSlice::whole(&ob),
                q_len,
                k_len,
                heads,
                head_dim,
            )
            .unwrap();
            b.commit_and_wait().unwrap();
        }
        let t_dense = Instant::now();
        {
            let b = gpu.begin_batch().unwrap();
            for _ in 0..iters {
                gpu.sdpa_bf16(
                    &b,
                    BufferSlice::whole(&qb),
                    BufferSlice::whole(&kb),
                    BufferSlice::whole(&vb),
                    BufferSlice::whole(&ob),
                    q_len,
                    k_len,
                    heads,
                    head_dim,
                )
                .unwrap();
            }
            b.commit_and_wait().unwrap();
        }
        let dense_ms = t_dense.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let dense_tf = (4.0 * (heads as f64) * (q_len as f64) * (k_len as f64) * (head_dim as f64))
            / (dense_ms * 1e-3)
            / 1e12;

        // Sparge topk=0.18
        {
            let b = gpu.begin_batch().unwrap();
            let _ = gpu
                .try_sdpa_sparge_d128_metal(
                    &b,
                    BufferSlice::whole(&qb),
                    BufferSlice::whole(&kb),
                    BufferSlice::whole(&vb),
                    BufferSlice::whole(&ob),
                    q_len,
                    k_len,
                    k_len.saturating_sub(64),
                    past,
                    tpf,
                    heads,
                    head_dim,
                    0.18,
                )
                .unwrap();
            b.commit_and_wait().unwrap();
        }
        let t_sp = Instant::now();
        {
            let b = gpu.begin_batch().unwrap();
            for _ in 0..iters {
                let _ = gpu
                    .try_sdpa_sparge_d128_metal(
                        &b,
                        BufferSlice::whole(&qb),
                        BufferSlice::whole(&kb),
                        BufferSlice::whole(&vb),
                        BufferSlice::whole(&ob),
                        q_len,
                        k_len,
                        k_len.saturating_sub(64),
                        past,
                        tpf,
                        heads,
                        head_dim,
                        0.18,
                    )
                    .unwrap();
            }
            b.commit_and_wait().unwrap();
        }
        let sp_ms = t_sp.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        println!(
            "[SDPA NAX]  {label}: Dense(NAX)={dense_ms:.2} ms ({dense_tf:.2} TFLOP/s) vs \
             Sparge(0.18)={sp_ms:.2} ms -> {:.2}x speedup",
            dense_ms / sp_ms
        );
    }

    // 3. 480p 3D VAE hot kernels: Direct NAX Conv3D, NAX mid.attn_1, and fused conv_out->RGB24
    {
        // 3a. Direct NAX Conv3D at 480p mid-high res [t=4, h=240, w=432, c=128->128]
        let (t, h, w, c_in, c_out) = (4usize, 240usize, 432usize, 128usize, 128usize);
        let rows = t * h * w;
        let x = gpu.alloc_zeroed_buffer(rows * c_in * 2).unwrap();
        let out = gpu.alloc_buffer(rows * c_out * 2).unwrap();
        let lin = GpuLinear::from_bf16_bytes(
            &gpu,
            c_out,
            27 * c_in,
            &vec![0u8; c_out * 27 * c_in * 2],
            None,
        )
        .unwrap();
        let tile_rows = (64 * 1024 * 1024 / (27 * c_in * 2)).min(rows);
        let cols = gpu.alloc_buffer(tile_rows * 27 * c_in * 2).unwrap();
        // Warmup & time im2col + GEMM
        let t_im = Instant::now();
        {
            let b = gpu.begin_batch().unwrap();
            let mut r0 = 0;
            while r0 < rows {
                let cr = (rows - r0).min(tile_rows);
                gpu.vae_im2col_causal_3d_bf16(
                    &b,
                    BufferSlice::whole(&x),
                    None,
                    BufferSlice::whole(&cols)
                        .subslice(0, cr * 27 * c_in * 2)
                        .unwrap(),
                    t,
                    h,
                    w,
                    c_in,
                    0,
                    r0,
                    cr,
                )
                .unwrap();
                lin.forward(
                    &gpu,
                    &b,
                    BufferSlice::whole(&cols)
                        .subslice(0, cr * 27 * c_in * 2)
                        .unwrap(),
                    BufferSlice::whole(&out)
                        .subslice(r0 * c_out * 2, cr * c_out * 2)
                        .unwrap(),
                    cr,
                )
                .unwrap();
                r0 += cr;
            }
            b.commit_and_wait().unwrap();
        }
        let im_ms = t_im.elapsed().as_secs_f64() * 1000.0;
        let t_nax = Instant::now();
        {
            let b = gpu.begin_batch().unwrap();
            let used = gpu
                .try_vae_conv3d_nax_metal(
                    &b,
                    BufferSlice::whole(&x),
                    None,
                    &lin,
                    None,
                    BufferSlice::whole(&out),
                    t,
                    h,
                    w,
                    c_in,
                    c_out,
                    0,
                )
                .unwrap();
            assert!(used);
            b.commit_and_wait().unwrap();
        }
        let nax_ms = t_nax.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[VAE Conv3D] [4x240x432, 128->128]: im2col+GEMM={im_ms:.2} ms vs Direct \
             NAX={nax_ms:.2} ms -> {:.2}x speedup",
            im_ms / nax_ms
        );

        // 3b. VAE mid.attn_1 at 480p [t_q=4, t_k=16, hw=1620, c=512]
        let (tq, tk, hw, c) = (4usize, 16usize, 1620usize, 512usize);
        let q = gpu.alloc_zeroed_buffer(tq * hw * c * 2).unwrap();
        let k = gpu.alloc_zeroed_buffer(tk * hw * c * 2).unwrap();
        let v = gpu.alloc_zeroed_buffer(tk * hw * c * 2).unwrap();
        let o = gpu.alloc_buffer(tq * hw * c * 2).unwrap();
        let sc = gpu
            .alloc_buffer(hw * (tk * hw).next_multiple_of(8) * 2)
            .unwrap();
        let t_sc = Instant::now();
        {
            let b = gpu.begin_batch().unwrap();
            gpu.vae_causal_attn_bf16(
                &b,
                BufferSlice::whole(&q),
                BufferSlice::whole(&k),
                BufferSlice::whole(&v),
                BufferSlice::whole(&o),
                tq,
                tk,
                hw,
                c,
            )
            .unwrap();
            b.commit_and_wait().unwrap();
        }
        let scalar_ms = t_sc.elapsed().as_secs_f64() * 1000.0;
        let t_nx = Instant::now();
        {
            let b = gpu.begin_batch().unwrap();
            let used = gpu
                .try_vae_causal_attn_nax_metal(
                    &b,
                    BufferSlice::whole(&q),
                    BufferSlice::whole(&k),
                    BufferSlice::whole(&v),
                    BufferSlice::whole(&o),
                    &sc,
                    tq,
                    tk,
                    hw,
                    c,
                )
                .unwrap();
            assert!(used);
            b.commit_and_wait().unwrap();
        }
        let nax_attn_ms = t_nx.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[VAE Attn]  480p mid.attn_1 [tq=4, tk=16, hw=1620, C=512]: scalar={scalar_ms:.2} ms \
             vs NAX={nax_attn_ms:.2} ms -> {:.2}x speedup",
            scalar_ms / nax_attn_ms
        );

        // 3c. VAE conv_out -> RGB24 at 480p [t=4, h=480, w=864, c=128->3]
        let (to, ho, wo, co) = (4usize, 480usize, 864usize, 128usize);
        let ro = to * ho * wo;
        let xo = gpu.alloc_zeroed_buffer(ro * co * 2).unwrap();
        let rgbo = gpu.alloc_buffer(ro * 3).unwrap();
        let l3 = GpuLinear::from_bf16_bytes(&gpu, 3, 27 * co, &vec![0u8; 3 * 27 * co * 2], None)
            .unwrap();
        let t_f3 = Instant::now();
        {
            let b = gpu.begin_batch().unwrap();
            let used = gpu
                .try_vae_conv3d_out3_rgb24_u8(
                    &b,
                    BufferSlice::whole(&xo),
                    None,
                    &l3,
                    BufferSlice::whole(&rgbo),
                    to,
                    ho,
                    wo,
                    co,
                    0,
                )
                .unwrap();
            assert!(used);
            b.commit_and_wait().unwrap();
        }
        let f3_ms = t_f3.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[VAE Out3]  480p conv_out->RGB24 [4x480x864, 128->3]: fused={f3_ms:.2} ms (0 im2col)"
        );
    }

    // 4. Full single-batch 4-block real-width (H=2048, 16 heads, 128 head_dim) INT8 DiT step: Dense
    //    vs Sparge(0.18) with 240p and 480p chunk sizes
    let mut arch = MovieRollArchConfig::default();
    arch.mm_double_blocks_depth = 4;
    arch.text_states_dim = 256;
    let cpu_dit = MovieRollDit::new_synthetic(arch.clone(), 2, true).unwrap();
    let gpu_dit = GpuMovieRollDit::from_cpu_dit(gpu.clone(), &cpu_dit, 4).unwrap();
    let rope =
        CompactRopeTable::new(16, 15, 27, arch.rope_dim_list, arch.rope_theta as f32).unwrap();
    let kv = gpu_dit.new_kv_state(16).unwrap();
    let tpf = 15 * 27;
    let win = vec![0.01_f32; 4 * tpf * 32];
    let llm = vec![0.01_f32; 32 * 256];
    let cond = TextCondition {
        llm_states: &llm,
        llm_valid_len: 32,
        byt5_states: None,
        byt5_valid_len: 0,
    };
    let _ = gpu_dit
        .denoise_window(
            &win,
            4,
            &[800.0; 4],
            &cond,
            &rope,
            &kv,
            AttentionPolicy::Dense,
            false,
        )
        .unwrap();
    let t_dit = Instant::now();
    let steps = 5;
    for _ in 0..steps {
        let _ = gpu_dit
            .denoise_window(
                &win,
                4,
                &[800.0; 4],
                &cond,
                &rope,
                &kv,
                AttentionPolicy::Dense,
                false,
            )
            .unwrap();
    }
    let step_4blk_ms = t_dit.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
    let est_54blk_ms = step_4blk_ms * (54.0 / 4.0);
    let sparge_policy = AttentionPolicy::ProtectedBlockSparse {
        topk_ratio: 0.18,
        dense_transition_windows: 0,
    };
    let _ = gpu_dit
        .denoise_window(
            &win,
            4,
            &[800.0; 4],
            &cond,
            &rope,
            &kv,
            sparge_policy,
            false,
        )
        .unwrap();
    let t_dit_sp = Instant::now();
    for _ in 0..steps {
        let _ = gpu_dit
            .denoise_window(
                &win,
                4,
                &[800.0; 4],
                &cond,
                &rope,
                &kv,
                sparge_policy,
                false,
            )
            .unwrap();
    }
    let sp_4blk_ms = t_dit_sp.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
    let sp_54blk_ms = sp_4blk_ms * (54.0 / 4.0);
    println!(
        "[DiT 1-Batch] 4 blocks (H=2048, INT8, 1620 tok): Dense={step_4blk_ms:.2} ms \
         (54L={est_54blk_ms:.1} ms) vs Sparge(0.18)={sp_4blk_ms:.2} ms (54L={sp_54blk_ms:.1} ms, \
         {:.2}x)",
        step_4blk_ms / sp_4blk_ms
    );
}
