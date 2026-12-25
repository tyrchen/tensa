//! CPU performance micro-benchmark comparing `faer` 0.24 (`pulp` SIMD + `rayon`) vs Apple
//! Accelerate AMX (`cblas_sgemm`), plus BF16 GEMM/GEMV and fused SIMD AdamW (`clade:DES-497`).
//!
//! Run with:
//! `cargo run --release -p tensa-cpu --example cpu_bench`
#![allow(clippy::print_stdout, clippy::cast_precision_loss)]

use std::time::Instant;

use half::bf16;
use tensa_core::Backend;
use tensa_cpu::{
    CpuContext, GemmEngine, bf16_gemm_nt, sgemm_f32_with_engine,
    simd::{adamw_step_f32_slice, sum_sq_f32},
};

fn bench_sgemm(label: &str, m: usize, n: usize, k: usize, iters: usize) {
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.01)
        .collect();
    let mut c_faer = vec![0.0_f32; m * n];
    let mut c_amx = vec![0.0_f32; m * n];

    // Warmup
    sgemm_f32_with_engine(
        GemmEngine::Faer,
        false,
        false,
        m,
        n,
        k,
        1.0,
        &a,
        &b,
        0.0,
        &mut c_faer,
    );
    sgemm_f32_with_engine(
        GemmEngine::Accelerate,
        false,
        false,
        m,
        n,
        k,
        1.0,
        &a,
        &b,
        0.0,
        &mut c_amx,
    );

    let max_diff = c_faer
        .iter()
        .zip(&c_amx)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);

    let t0 = Instant::now();
    for _ in 0..iters {
        sgemm_f32_with_engine(
            GemmEngine::Faer,
            false,
            false,
            m,
            n,
            k,
            1.0,
            &a,
            &b,
            0.0,
            &mut c_faer,
        );
    }
    let dt_faer = t0.elapsed().as_secs_f64() / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        sgemm_f32_with_engine(
            GemmEngine::Accelerate,
            false,
            false,
            m,
            n,
            k,
            1.0,
            &a,
            &b,
            0.0,
            &mut c_amx,
        );
    }
    let dt_amx = t1.elapsed().as_secs_f64() / (iters as f64);

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let gflops_faer = flops / dt_faer / 1e9;
    let gflops_amx = flops / dt_amx / 1e9;
    println!(
        "{label:<22} | {m:>4}x{n:<4}x{k:<4} | faer: {gflops_faer:>7.1} GFLOP/s ({:>6.2} ms) | \
         AMX/BLAS: {gflops_amx:>7.1} GFLOP/s ({:>6.2} ms) | ratio: {:>4.2}x | diff: {max_diff:.2e}",
        dt_faer * 1e3,
        dt_amx * 1e3,
        gflops_amx / gflops_faer,
    );
}

fn main() {
    let ctx = CpuContext::new();
    println!(
        "tensa-cpu bench | device: {} | logical cores: {} | working set: {:.1} GiB",
        ctx.device_name(),
        ctx.logical_cores(),
        (ctx.recommended_max_working_set_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
    );
    println!("{}", "-".repeat(118));

    bench_sgemm("tiny_lora_proj", 32, 16, 1536, 200);
    bench_sgemm("small_gemm", 64, 512, 512, 100);
    bench_sgemm("llm_qkv_prefill", 512, 1536, 1536, 20);
    bench_sgemm("llm_mlp_up", 512, 8960, 1536, 10);
    bench_sgemm("large_square_2048", 2048, 2048, 2048, 5);

    // BF16 GEMV & GEMM
    let (m, n, k) = (1, 4096, 4096);
    let x: Vec<bf16> = (0..m * k)
        .map(|i| bf16::from_f32((i % 19) as f32 * 0.05))
        .collect();
    let w: Vec<bf16> = (0..n * k)
        .map(|i| bf16::from_f32((i % 23) as f32 * 0.02))
        .collect();
    let mut y = vec![bf16::ZERO; m * n];
    bf16_gemm_nt(&x, &w, None, &mut y, m, n, k);
    let t_gemv = Instant::now();
    let gemv_iters = 50;
    for _ in 0..gemv_iters {
        bf16_gemm_nt(&x, &w, None, &mut y, m, n, k);
    }
    let dt_gemv = t_gemv.elapsed().as_secs_f64() / (gemv_iters as f64);
    let bw_gb_s = ((n * k * 2) as f64) / dt_gemv / 1e9;
    println!(
        "bf16_gemv_4096x4096    |    1x4096x4096 | {:.2} ms | effective weight BW: {:.1} GB/s",
        dt_gemv * 1e3,
        bw_gb_s
    );

    // Fused SIMD AdamW (16M params = 256 MB traffic)
    let count = 16_000_000;
    let mut param = vec![0.1_f32; count];
    let mut grad = vec![0.01_f32; count];
    let mut m_buf = vec![0.0_f32; count];
    let mut v_buf = vec![0.0_f32; count];
    let mut param_bf16 = vec![bf16::ZERO; count];
    let _gn = sum_sq_f32(&grad);
    let t_opt = Instant::now();
    let opt_iters = 10;
    for _ in 0..opt_iters {
        adamw_step_f32_slice(
            &mut param,
            &mut grad,
            &mut m_buf,
            &mut v_buf,
            Some(&mut param_bf16),
            1e-4,
            0.9,
            0.999,
            1e-8,
            0.01,
            1.0,
            0.1,
            0.001,
            false,
        );
    }
    let dt_opt = t_opt.elapsed().as_secs_f64() / (opt_iters as f64);
    // Read(p,g,m,v)=16B + Write(p,m,v,p_bf16)=14B => 30 B/param
    let opt_bw = (count as f64 * 30.0) / dt_opt / 1e9;
    println!(
        "adamw_f32_sync_16M     | 16,000,000 els | {:.2} ms | effective memory BW: {:.1} GB/s",
        dt_opt * 1e3,
        opt_bw
    );
}
