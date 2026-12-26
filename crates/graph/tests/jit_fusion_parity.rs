//! End-to-end parity & dynamic-shape zero-recompilation tests for `tensa-graph` across CPU and
//! Apple Metal (`clade:DES-497`, M2-PR1).
#![forbid(unsafe_code)]

use std::sync::Arc;

use anyhow::Result;
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_graph::{
    FusedStage, GraphBuilder, GraphReduceOp, GraphUnaryOp, JitBackend, JitCompiler,
    build_fusion_plan,
};
use tensa_tensor::{Device, Tensor};

fn run_jit_suite<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let compiler = JitCompiler::new(dev.clone());

    // 1. Deep 10-op elementwise DAG (plus dead-code branch to verify DCE) -> fuses into 1 kernel!
    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let y = gb.input(DType::F32);
    let z = gb.input(DType::F32);
    let _dead = gb.unary(GraphUnaryOp::Exp, z); // unreachable -> eliminated by DCE
    let s1 = gb.add(x, y);
    let s2 = gb.silu(s1);
    let s3 = gb.gelu(y);
    let s4 = gb.mul(s2, s3);
    let s5 = gb.affine(s4, 1.35, -0.25);
    let s6 = gb.tanh(s5);
    let s7 = gb.add(s6, z);
    let out = gb.unary(GraphUnaryOp::Softplus, s7);
    let graph = gb.finish(vec![out]);

    let compiled = compiler.compile(&graph)?;
    assert_eq!(
        compiled.plan().stages.len(),
        1,
        "10-op DAG must fuse into 1 stage"
    );
    assert_eq!(
        compiled.plan().original_op_count,
        8,
        "DCE must drop dead exp node"
    );
    assert_eq!(compiler.stats().cache_misses, 1);

    // Execute across 4 completely different dynamic shapes — ZERO recompilation!
    for &(rows, cols) in &[(4, 16), (17, 63), (32, 128), (1, 513)] {
        let n = rows * cols;
        let xv: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.03).sin()).collect();
        let yv: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).cos()).collect();
        let zv: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin() * 0.5).collect();
        let xt = Tensor::from_slice_f32(dev, &xv, [rows, cols])?;
        let yt = Tensor::from_slice_f32(dev, &yv, [rows, cols])?;
        let zt = Tensor::from_slice_f32(dev, &zv, [rows, cols])?;

        let jit_out = compiled.run(&[&xt, &yt, &zt])?.remove(0);

        // Eager reference
        let eager_out = xt
            .add(&yt)?
            .silu()?
            .mul(&yt.gelu()?)?
            .affine(1.35, -0.25)?
            .tanh()?
            .add(&zt)?
            .softplus()?;

        assert_parity(
            &format!("{label}:fused_elem_{rows}x{cols}"),
            &jit_out.to_vec_f32()?,
            &eager_out.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    assert_eq!(
        compiler.stats().cache_misses,
        1,
        "dynamic shapes must NOT trigger recompilation"
    );

    // Compiling a second structurally identical graph hits cache!
    let _compiled2 = compiler.compile(&graph)?;
    assert_eq!(compiler.stats().cache_hits, 1);

    // 2. Fused Elementwise + Row Reduction (Mean, Sum, Max, LogSumExp) in ONE single-pass kernel
    for &(op, name) in &[
        (GraphReduceOp::Sum, "sum"),
        (GraphReduceOp::Mean, "mean"),
        (GraphReduceOp::Max, "max"),
        (GraphReduceOp::LogSumExp, "lse"),
    ] {
        let mut rb = GraphBuilder::new();
        let a = rb.input(DType::F32);
        let b = rb.input(DType::F32);
        let diff = rb.sub(a, b);
        let sq = rb.square(diff);
        let scaled = rb.affine(sq, 0.5, 0.1);
        let red = rb.reduce_last(op, scaled, false);
        let rg = rb.finish(vec![red]);
        let rcomp = compiler.compile(&rg)?;
        assert_eq!(
            rcomp.plan().stages.len(),
            1,
            "elementwise chain + row reduce `{name}` must fuse into 1 kernel"
        );

        let rows = 13;
        let cols = 300; // > 256 threads to exercise multi-stride SIMD/warp reduction loop
        let av: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.013).sin())
            .collect();
        let bv: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.019).cos())
            .collect();
        let at = Tensor::from_slice_f32(dev, &av, [rows, cols])?;
        let bt = Tensor::from_slice_f32(dev, &bv, [rows, cols])?;

        let jit_r = rcomp.run(&[&at, &bt])?.remove(0);
        let mid = at.sub(&bt)?.square()?.affine(0.5, 0.1)?;
        let eager_r = match op {
            GraphReduceOp::Sum => mid.sum_dim(-1, false)?,
            GraphReduceOp::Mean => mid.mean_dim(-1, false)?,
            GraphReduceOp::Max => mid.max_dim(-1, false)?,
            GraphReduceOp::LogSumExp => mid.logsumexp(-1, false)?,
        };
        let red_tol = ParityTolerance {
            max_abs_err: 5e-4,
            min_cosine_sim: 0.999_99,
            max_relative_l2: Some(1e-5),
        };
        assert_parity(
            &format!("{label}:fused_reduce_{name}"),
            &jit_r.to_vec_f32()?,
            &eager_r.to_vec_f32()?,
            red_tol,
        )?;
    }

    // 3. Mixed Matmul -> Fused Epilogue -> Fused Row Mean DAG
    let mut mb = GraphBuilder::new();
    let x_in = mb.input(DType::F32);
    let w_in = mb.input(DType::F32);
    let mm = mb.matmul(x_in, w_in, false, true);
    let act = mb.gelu(mm);
    let sq = mb.square(act);
    let row_mean = mb.reduce_last(GraphReduceOp::Mean, sq, true);
    let mg = mb.finish(vec![row_mean]);
    let mcomp = compiler.compile(&mg)?;
    assert_eq!(
        mcomp.plan().stages.len(),
        2,
        "Matmul + [gelu -> square -> mean] must lower to 2 stages (Matmul + 1 fused kernel)"
    );

    let xm = Tensor::from_slice_f32(
        dev,
        &(0..16 * 32)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect::<Vec<_>>(),
        [16, 32],
    )?;
    let wm = Tensor::from_slice_f32(
        dev,
        &(0..64 * 32)
            .map(|i| ((i as f32) * 0.05).cos())
            .collect::<Vec<_>>(),
        [64, 32],
    )?;
    let jit_m = mcomp.run(&[&xm, &wm])?.remove(0);
    let eager_m = xm
        .matmul_transposed(&wm, false, true)?
        .gelu()?
        .square()?
        .mean_dim(-1, true)?;
    assert_parity(
        &format!("{label}:matmul_fused_epilogue_reduce"),
        &jit_m.to_vec_f32()?,
        &eager_m.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    Ok(())
}

#[test]
fn test_should_pass_jit_fusion_parity_and_zero_recompilation_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    run_jit_suite(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_jit_fusion_parity_and_zero_recompilation_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    run_jit_suite(&dev, "metal")
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA driver"]
fn test_should_pass_jit_fusion_parity_and_zero_recompilation_on_cuda() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
    run_jit_suite(&dev, "cuda")
}

#[test]
fn test_should_emit_valid_parameterized_metal_and_cuda_sources() {
    let mut gb = GraphBuilder::new();
    let a = gb.input(DType::F32);
    let b = gb.input(DType::F32);
    let sa = gb.silu(a);
    let c = gb.mul(sa, b);
    let r = gb.reduce_last(GraphReduceOp::LogSumExp, c, false);
    let g = gb.finish(vec![r]);
    let plan = build_fusion_plan(&g);
    assert_eq!(plan.stages.len(), 1);
    if let FusedStage::Fused(spec) = &plan.stages[0] {
        let (msl, cuda) = JitCompiler::<CpuContext>::inspect_generated_sources(spec);
        assert!(msl.contains("kernel void tensa_jit_kernel("));
        assert!(msl.contains("simd_max("));
        assert!(msl.contains("simd_sum("));
        assert!(cuda.contains("extern \"C\" __global__ void tensa_jit_kernel("));
        assert!(cuda.contains("warp_max("));
        assert!(cuda.contains("warp_sum("));
    }
}
