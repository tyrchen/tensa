//! Real-hardware benchmark comparing eager unfused `tensa-tensor` chains vs parameterized JIT
//! fused kernels (`tensa-graph`) on CPU and Apple Metal (`clade:DES-497`, M2-PR1).
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout)]

use std::{sync::Arc, time::Instant};

use anyhow::Result;
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_graph::{GraphBuilder, GraphReduceOp, GraphUnaryOp, JitBackend, JitCompiler};
use tensa_tensor::{Device, Tensor};

fn bench_device<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let compiler = JitCompiler::new(dev.clone());

    // Benchmark 1: 8-op bandwidth-bound Transformer activation chain (4M elements = 16 MiB/tensor)
    let (rows, cols) = (2048_usize, 2048_usize);
    let n = rows * cols;
    let xv: Vec<f32> = (0..n).map(|i| ((i % 997) as f32) * 0.003 - 1.5).collect();
    let yv: Vec<f32> = (0..n).map(|i| ((i % 991) as f32) * 0.003 - 1.4).collect();
    let zv: Vec<f32> = (0..n).map(|i| ((i % 983) as f32) * 0.002 - 1.0).collect();
    let xt = Tensor::from_slice_f32(dev, &xv, [rows, cols])?;
    let yt = Tensor::from_slice_f32(dev, &yv, [rows, cols])?;
    let zt = Tensor::from_slice_f32(dev, &zv, [rows, cols])?;

    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let y = gb.input(DType::F32);
    let z = gb.input(DType::F32);
    let s1 = gb.add(x, y);
    let s2 = gb.silu(s1);
    let s3 = gb.gelu(y);
    let s4 = gb.mul(s2, s3);
    let s5 = gb.affine(s4, 1.25, -0.1);
    let s6 = gb.tanh(s5);
    let s7 = gb.add(s6, z);
    let out = gb.unary(GraphUnaryOp::Softplus, s7);
    let g_elem = gb.finish(vec![out]);
    let compiled_elem = compiler.compile(&g_elem)?;

    // Warmup
    let _ = compiled_elem.run(&[&xt, &yt, &zt])?;
    let _ = xt
        .add(&yt)?
        .silu()?
        .mul(&yt.gelu()?)?
        .affine(1.25, -0.1)?
        .tanh()?
        .add(&zt)?
        .softplus()?;

    let iters = 15;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = xt
            .add(&yt)?
            .silu()?
            .mul(&yt.gelu()?)?
            .affine(1.25, -0.1)?
            .tanh()?
            .add(&zt)?
            .softplus()?;
    }
    let eager_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = compiled_elem.run(&[&xt, &yt, &zt])?;
    }
    let fused_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    let io_bytes = (4 * n * 4) as f64; // 3 reads + 1 write
    let bw_gbs = io_bytes / (fused_ms * 1e-3) / 1e9;
    println!(
        "[{label}] 8-op elem (2048x2048): eager={eager_ms:.2} ms | fused={fused_ms:.2} ms | \
         speedup={:.2}x | eff_bw={bw_gbs:.1} GB/s",
        eager_ms / fused_ms
    );

    // Benchmark 2: Fused 4-op Elementwise + Row Mean Reduction (2048x2048 -> 2048)
    let mut rb = GraphBuilder::new();
    let a = rb.input(DType::F32);
    let b = rb.input(DType::F32);
    let d = rb.sub(a, b);
    let sq = rb.square(d);
    let sc = rb.affine(sq, 0.5, 1e-5);
    let rm = rb.reduce_last(GraphReduceOp::Mean, sc, false);
    let g_red = rb.finish(vec![rm]);
    let compiled_red = compiler.compile(&g_red)?;

    let _ = compiled_red.run(&[&xt, &yt])?;
    let _ = xt
        .sub(&yt)?
        .square()?
        .affine(0.5, 1e-5)?
        .mean_dim(-1, false)?;

    let t2 = Instant::now();
    for _ in 0..iters {
        let _ = xt
            .sub(&yt)?
            .square()?
            .affine(0.5, 1e-5)?
            .mean_dim(-1, false)?;
    }
    let red_eager_ms = t2.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let t3 = Instant::now();
    for _ in 0..iters {
        let _ = compiled_red.run(&[&xt, &yt])?;
    }
    let red_fused_ms = t3.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    let red_io_bytes = (2 * n * 4 + rows * 4) as f64;
    let red_bw_gbs = red_io_bytes / (red_fused_ms * 1e-3) / 1e9;
    println!(
        "[{label}] 4-op+mean (2048x2048): eager={red_eager_ms:.2} ms | fused={red_fused_ms:.2} ms \
         | speedup={:.2}x | eff_bw={red_bw_gbs:.1} GB/s | jit_compile_us={}",
        red_eager_ms / red_fused_ms,
        compiler.stats().total_compile_us
    );
    Ok(())
}

fn main() -> Result<()> {
    let cpu_dev = Device::new(Arc::new(CpuContext::new()))?;
    bench_device(&cpu_dev, "CPU")?;

    #[cfg(target_os = "macos")]
    {
        let metal_dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        bench_device(&metal_dev, "Metal")?;
    }
    Ok(())
}
