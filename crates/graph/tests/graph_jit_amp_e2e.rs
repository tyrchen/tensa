//! Strictly orthogonal, deterministic, zero-network E2E test suite for `tensa-graph`:
//! Lazy IR construction, BLAKE3 structural hashing, DCE, fusion partitioning, shape-polymorphic
//! JIT compilation & cache reuse across CPU and Apple Metal, `MemoryPlanner` static liveness,
//! activation `checkpoint()` + `PhiloxState` replay + `RematBudgetPlanner`, AMP (`autocast`,
//! `GradScaler`, `Fp8DelayedScaler`), `CpuOffloadManager`, and `StepRunner` end-to-end training
//! with zero allocator leak verification.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::{collections::HashMap, sync::Arc};

use anyhow::Result;
use tensa_autograd::{Variable, no_grad};
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::{ARENA_ALIGN, DType};
use tensa_cpu::CpuContext;
use tensa_graph::{
    AmpOpClass, AutocastGuard, AutocastPolicy, CpuOffloadManager, Fp8DelayedScaler,
    FusedKernelKind, FusedStage, GradScaler, GraphBinaryOp, GraphBuilder, GraphError,
    GraphReduceOp, GraphUnaryOp, JitBackend, JitCompiler, LayerCost, MemoryPlanner,
    RematBudgetPlanner, StepRunner, autocast, build_fusion_plan, checkpoint, current_autocast,
    emit_cuda_source, emit_metal_msl,
};
use tensa_tensor::{Device, PrimBackend, Shape, Tensor};

fn cpu_device() -> Result<Device<CpuContext>> {
    Ok(Device::new(Arc::new(CpuContext::new()))?)
}

#[cfg(target_os = "macos")]
fn metal_device() -> Result<Device<tensa_metal::MetalContext>> {
    Ok(Device::new(Arc::new(tensa_metal::MetalContext::new()?))?)
}

fn det_sin(n: usize, freq: f32, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * freq).sin() * scale + bias)
        .collect()
}

fn det_cos(n: usize, freq: f32, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * freq).cos() * scale + bias)
        .collect()
}

fn reduce_tol() -> ParityTolerance {
    ParityTolerance {
        max_abs_err: 1e-3,
        min_cosine_sim: 0.999_99,
        max_relative_l2: Some(1e-4),
    }
}

// ================================================================================================
// Section 1: Lazy IR Construction, BLAKE3 Structural Hashing, DCE & Fusion Partitioning
// ================================================================================================

#[test]
fn e2e_ir_structural_hash_determinism_and_sensitivity() {
    let build_base = |unary: GraphUnaryOp,
                      bin: GraphBinaryOp,
                      cval: f32,
                      dt: DType,
                      trans_b: bool,
                      swap_out: bool| {
        let mut gb = GraphBuilder::new();
        let x = gb.input(dt);
        let y = gb.input(dt);
        let c = gb.constant(cval);
        let u = gb.unary(unary, x);
        let b = gb.binary(bin, u, c);
        let mm = gb.matmul(b, y, false, trans_b);
        let outs = if swap_out { vec![b, mm] } else { vec![mm] };
        gb.finish(outs)
    };

    let g0 = build_base(
        GraphUnaryOp::Silu,
        GraphBinaryOp::Add,
        1.0,
        DType::F32,
        false,
        false,
    );
    let g0_clone = build_base(
        GraphUnaryOp::Silu,
        GraphBinaryOp::Add,
        1.0,
        DType::F32,
        false,
        false,
    );
    let h0 = g0.structural_hash();
    assert_eq!(h0.len(), 64, "BLAKE3 hex digest must be 64 chars");
    assert_eq!(
        h0,
        g0_clone.structural_hash(),
        "identical graphs must produce identical BLAKE3 hashes"
    );

    let variants = [
        (
            "unary_op",
            build_base(
                GraphUnaryOp::Gelu,
                GraphBinaryOp::Add,
                1.0,
                DType::F32,
                false,
                false,
            ),
        ),
        (
            "binary_op",
            build_base(
                GraphUnaryOp::Silu,
                GraphBinaryOp::Sub,
                1.0,
                DType::F32,
                false,
                false,
            ),
        ),
        (
            "constant_val",
            build_base(
                GraphUnaryOp::Silu,
                GraphBinaryOp::Add,
                1.0001,
                DType::F32,
                false,
                false,
            ),
        ),
        (
            "dtype",
            build_base(
                GraphUnaryOp::Silu,
                GraphBinaryOp::Add,
                1.0,
                DType::BF16,
                false,
                false,
            ),
        ),
        (
            "matmul_trans_b",
            build_base(
                GraphUnaryOp::Silu,
                GraphBinaryOp::Add,
                1.0,
                DType::F32,
                true,
                false,
            ),
        ),
        (
            "outputs",
            build_base(
                GraphUnaryOp::Silu,
                GraphBinaryOp::Add,
                1.0,
                DType::F32,
                false,
                true,
            ),
        ),
    ];
    for (tag, g) in variants {
        assert_ne!(
            h0,
            g.structural_hash(),
            "structural_hash must be sensitive to `{tag}`"
        );
    }
}

#[test]
fn e2e_dce_prunes_disconnected_and_unused_branches() -> Result<()> {
    let dev = cpu_device()?;
    let compiler = JitCompiler::new(dev.clone());

    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let y = gb.input(DType::F32);
    let unused_w = gb.input(DType::F32);

    // Dead branch 1: deep elementwise chain
    let d1 = gb.unary(GraphUnaryOp::Exp, x);
    let d2 = gb.binary(GraphBinaryOp::Mul, d1, y);
    let _d3 = gb.unary(GraphUnaryOp::Softplus, d2);
    // Dead branch 2: Matmul -> Softmax -> ReduceLast
    let dm = gb.matmul(x, unused_w, false, true);
    let ds = gb.softmax_last(dm, false);
    let _dr = gb.reduce_last(GraphReduceOp::Sum, ds, false);

    // Live branch: 3 ops only
    let l1 = gb.add(x, y);
    let l2 = gb.silu(l1);
    let live_out = gb.affine(l2, 2.0, -0.5);
    let graph = gb.finish(vec![live_out]);

    let plan = build_fusion_plan(&graph);
    assert_eq!(
        plan.original_op_count, 3,
        "DCE must eliminate all 6 dead ops across elementwise/matmul/softmax/reduce branches"
    );
    assert_eq!(
        plan.stages.len(),
        1,
        "live branch must collapse to 1 fused stage"
    );

    let compiled = compiler.compile(&graph)?;
    let xt = Tensor::from_slice_f32(&dev, &det_sin(48, 0.11, 1.0, 0.0), [6, 8])?;
    let yt = Tensor::from_slice_f32(&dev, &det_cos(48, 0.13, 1.0, 0.0), [6, 8])?;
    // Even an incompatible shape on `unused_w` succeeds because DCE dropped it completely!
    let wt = Tensor::from_slice_f32(&dev, &[1.0, 2.0], [2])?;
    let jit_out = compiled.run(&[&xt, &yt, &wt])?.remove(0);
    let eager_out = xt.add(&yt)?.silu()?.affine(2.0, -0.5)?;
    assert_parity(
        "dce_live_branch",
        &jit_out.to_vec_f32()?,
        &eager_out.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn e2e_fusion_multi_consumer_materialization_and_diamond_dag() -> Result<()> {
    let dev = cpu_device()?;
    let compiler = JitCompiler::new(dev.clone());

    // Shared stem `stem = silu(x + y)` feeds TWO materialized consumers:
    //   branch A: reduce_last(Sum, square(stem))
    //   branch B: reduce_last(Max, affine(stem, -1.5, 0.25))
    // Plus direct output `stem` as output[0] -> 3 stages total, no recomputation of `stem`.
    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let y = gb.input(DType::F32);
    let sum_xy = gb.add(x, y);
    let stem = gb.silu(sum_xy);

    let a1 = gb.square(stem);
    let out_a = gb.reduce_last(GraphReduceOp::Sum, a1, false);

    let b1 = gb.affine(stem, -1.5, 0.25);
    let out_b = gb.reduce_last(GraphReduceOp::Max, b1, true);

    let graph = gb.finish(vec![stem, out_a, out_b]);
    let plan = build_fusion_plan(&graph);
    assert_eq!(
        plan.stages.len(),
        3,
        "diamond with shared materialized stem + 2 fused reduce branches must lower to 3 stages"
    );

    let compiled = compiler.compile(&graph)?;
    let xt = Tensor::from_slice_f32(&dev, &det_sin(160, 0.09, 1.2, 0.0), [10, 16])?;
    let yt = Tensor::from_slice_f32(&dev, &det_cos(160, 0.07, 0.8, 0.1), [10, 16])?;
    let outs = compiled.run(&[&xt, &yt])?;
    assert_eq!(outs.len(), 3);

    let eager_stem = xt.add(&yt)?.silu()?;
    let eager_a = eager_stem.square()?.sum_dim(-1, false)?;
    let eager_b = eager_stem.affine(-1.5, 0.25)?.max_dim(-1, true)?;

    assert_parity(
        "diamond_stem",
        &outs[0].to_vec_f32()?,
        &eager_stem.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "diamond_sum",
        &outs[1].to_vec_f32()?,
        &eager_a.to_vec_f32()?,
        reduce_tol(),
    )?;
    assert_parity(
        "diamond_max",
        &outs[2].to_vec_f32()?,
        &eager_b.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_eq!(outs[2].dims(), &[10, 1]);
    Ok(())
}

#[test]
fn e2e_fusion_ratio_and_kernel_canonical_cache_key_across_graphs() -> Result<()> {
    let dev = cpu_device()?;
    let compiler = JitCompiler::new(dev);

    // Graph A: pure 6-op chain
    let mut ga = GraphBuilder::new();
    let ax = ga.input(DType::F32);
    let ay = ga.input(DType::F32);
    let a1 = ga.add(ax, ay);
    let a2 = ga.silu(a1);
    let a3 = ga.gelu(a2);
    let a4 = ga.mul(a3, ay);
    let a5 = ga.affine(a4, 0.75, 0.1);
    let a6 = ga.relu(a5);
    let graph_a = ga.finish(vec![a6]);

    // Graph B: identical 6-op chain shifted by 4 dead prefix nodes so all NodeIds differ!
    let mut gb = GraphBuilder::new();
    let bx = gb.input(DType::F32);
    let by = gb.input(DType::F32);
    let _dead0 = gb.constant(42.0);
    let _dead1 = gb.unary(GraphUnaryOp::Exp, bx);
    let _dead2 = gb.unary(GraphUnaryOp::Cos, by);
    let _dead3 = gb.sub(bx, by);
    let b1 = gb.add(bx, by);
    let b2 = gb.silu(b1);
    let b3 = gb.gelu(b2);
    let b4 = gb.mul(b3, by);
    let b5 = gb.affine(b4, 0.75, 0.1);
    let b6 = gb.relu(b5);
    let graph_b = gb.finish(vec![b6]);

    assert_ne!(
        graph_a.structural_hash(),
        graph_b.structural_hash(),
        "raw graphs differ due to dead nodes"
    );

    let comp_a = compiler.compile(&graph_a)?;
    assert_eq!(comp_a.plan().fusion_ratio(), 6.0);
    assert_eq!(compiler.stats().cache_misses, 1);
    assert_eq!(compiler.stats().cache_hits, 0);

    let comp_b = compiler.compile(&graph_b)?;
    assert_eq!(comp_b.plan().fusion_ratio(), 6.0);
    assert_eq!(
        compiler.stats().cache_misses,
        1,
        "canonicalized fused kernel key must match despite shifted NodeIds"
    );
    assert_eq!(compiler.stats().cache_hits, 1);
    Ok(())
}

#[test]
fn e2e_codegen_emits_valid_metal_and_cuda_for_all_ops_and_reductions() {
    for &rop in &[
        GraphReduceOp::Sum,
        GraphReduceOp::Mean,
        GraphReduceOp::Max,
        GraphReduceOp::LogSumExp,
    ] {
        let mut gb = GraphBuilder::new();
        let a = gb.input(DType::F32);
        let b = gb.input(DType::F32);
        let cond = gb.input(DType::F32);
        let c = gb.constant(1.5);
        let t1 = gb.unary(GraphUnaryOp::Abs, a);
        let t2 = gb.add(t1, c);
        let t3 = gb.unary(GraphUnaryOp::Rsqrt, t2);
        let t4 = gb.unary(
            GraphUnaryOp::Clamp {
                min: -2.0,
                max: 2.0,
            },
            b,
        );
        let t5 = gb.binary(GraphBinaryOp::Max, t3, t4);
        let t6 = gb.binary(GraphBinaryOp::Min, t5, c);
        let t7 = gb.where_cond(cond, t6, t4);
        let t8 = gb.unary(GraphUnaryOp::Softplus, t7);
        let red = gb.reduce_last(rop, t8, false);
        let g = gb.finish(vec![red]);
        let plan = build_fusion_plan(&g);
        assert_eq!(plan.stages.len(), 1);
        let FusedStage::Fused(spec) = &plan.stages[0] else {
            panic!("expected fused stage");
        };
        assert_eq!(spec.fused_op_count(), 10);
        let msl = emit_metal_msl(spec);
        let cuda = emit_cuda_source(spec);

        assert!(msl.contains("kernel void tensa_jit_kernel("));
        assert!(msl.contains("precise::rsqrt("));
        assert!(msl.contains("struct FusedUniforms"));
        assert!(cuda.contains("extern \"C\" __global__ void tensa_jit_kernel("));
        assert!(cuda.contains("rsqrtf("));
        assert!(cuda.contains("fmaxf("));
        assert!(cuda.contains("fminf("));
        match rop {
            GraphReduceOp::Sum | GraphReduceOp::Mean => {
                assert!(msl.contains("simd_sum("));
                assert!(cuda.contains("warp_sum("));
            }
            GraphReduceOp::Max => {
                assert!(msl.contains("simd_max("));
                assert!(cuda.contains("warp_max("));
            }
            GraphReduceOp::LogSumExp => {
                assert!(msl.contains("simd_max(") && msl.contains("simd_sum("));
                assert!(cuda.contains("warp_max(") && cuda.contains("warp_sum("));
            }
        }
    }
}

#[test]
fn e2e_jit_error_handling_input_arity_and_scalar_reduce() -> Result<()> {
    let dev = cpu_device()?;
    let compiler = JitCompiler::new(dev.clone());

    let mut gb = GraphBuilder::new();
    let a = gb.input(DType::F32);
    let b = gb.input(DType::F32);
    let s = gb.add(a, b);
    let compiled = compiler.compile(&gb.finish(vec![s]))?;

    let t = Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0, 4.0], [2, 2])?;
    let err_few = compiled.run(&[&t]).unwrap_err();
    assert!(matches!(err_few, GraphError::InvalidGraph(_)));
    let err_many = compiled.run(&[&t, &t, &t]).unwrap_err();
    assert!(matches!(err_many, GraphError::InvalidGraph(_)));

    // ReduceLast on 0-D scalar must return InvalidGraph
    let mut rb = GraphBuilder::new();
    let rx = rb.input(DType::F32);
    let rr = rb.reduce_last(GraphReduceOp::Sum, rx, false);
    let rcomp = compiler.compile(&rb.finish(vec![rr]))?;
    let scalar = Tensor::from_slice_f32(&dev, &[3.5], Shape::scalar())?;
    let err_scalar = rcomp.run(&[&scalar]).unwrap_err();
    assert!(matches!(err_scalar, GraphError::InvalidGraph(_)));
    Ok(())
}

// ================================================================================================
// Section 2: Shape-Polymorphic JIT Compilation, Cache Reuse & 8-16 Chained Ops Parity
// ================================================================================================

fn run_14_op_chain_polymorphic<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let compiler = JitCompiler::new(dev.clone());

    // 14 chained ops: add, mul, silu, gelu, relu, abs, exp, log, rsqrt, sin, cos, clamp,
    // where_cond, affine + constant
    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let y = gb.input(DType::F32);
    let cond = gb.input(DType::F32);
    let eps = gb.constant(0.5);

    let o1 = gb.add(x, y); // 1
    let o2 = gb.silu(o1); // 2
    let o3 = gb.gelu(y); // 3
    let o4 = gb.mul(o2, o3); // 4
    let o5 = gb.relu(o4); // 5
    let o6 = gb.unary(GraphUnaryOp::Abs, o1); // 6
    let o7 = gb.add(o6, eps); // 7 (strictly >= 0.5)
    let o8 = gb.unary(GraphUnaryOp::Rsqrt, o7); // 8
    let o9 = gb.unary(GraphUnaryOp::Log, o7); // 9
    let o10 = gb.unary(GraphUnaryOp::Sin, o8); // 10
    let o11 = gb.unary(GraphUnaryOp::Cos, o9); // 11
    let o12_in = gb.affine(o5, 0.25, -0.5);
    let o12 = gb.unary(GraphUnaryOp::Exp, o12_in); // 12 (+ affine)
    let o13_in = gb.add(o10, o11);
    let o13 = gb.unary(
        GraphUnaryOp::Clamp {
            min: -1.25,
            max: 1.25,
        },
        o13_in,
    ); // 13 (+ add)
    let o14 = gb.where_cond(cond, o12, o13); // 14
    let g = gb.finish(vec![o14]);

    let compiled = compiler.compile(&g)?;
    assert_eq!(compiled.plan().stages.len(), 1);
    assert!(compiled.plan().original_op_count >= 15);
    assert_eq!(compiler.stats().cache_misses, 1);

    let shapes: &[&[usize]] = &[&[4, 16], &[8, 32], &[13, 29], &[1, 311], &[3, 7, 19]];
    for &dims in shapes {
        let n: usize = dims.iter().product();
        let xv = det_sin(n, 0.037, 1.3, 0.1);
        let yv = det_cos(n, 0.053, 1.1, -0.2);
        let cv: Vec<f32> = (0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect();
        let xt = Tensor::from_slice_f32(dev, &xv, dims)?;
        let yt = Tensor::from_slice_f32(dev, &yv, dims)?;
        let ct = Tensor::from_slice_f32(dev, &cv, dims)?;

        let jit_out = compiled.run(&[&xt, &yt, &ct])?.remove(0);
        assert_eq!(jit_out.dims(), dims);

        // Eager reference
        let e1 = xt.add(&yt)?;
        let e2 = e1.silu()?;
        let e3 = yt.gelu()?;
        let e4 = e2.mul(&e3)?;
        let e5 = e4.relu()?;
        let e7 = e1.abs()?.add_scalar(0.5)?;
        let e8 = e7.rsqrt()?;
        let e9 = e7.log()?;
        let e10 = e8.sin()?;
        let e11 = e9.cos()?;
        let e12 = e5.affine(0.25, -0.5)?.exp()?;
        let e13 = e10.add(&e11)?.clamp(-1.25, 1.25)?;
        let eager_out = e12.where_cond(&ct, &e13)?;

        assert_parity(
            &format!("{label}:chain14_{dims:?}"),
            &jit_out.to_vec_f32()?,
            &eager_out.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    assert_eq!(
        compiler.stats().cache_misses,
        1,
        "{label}: shape-polymorphic runs must incur zero recompilations"
    );
    Ok(())
}

#[test]
fn e2e_jit_14_op_elementwise_chain_polymorphic_shapes_cpu() -> Result<()> {
    let dev = cpu_device()?;
    run_14_op_chain_polymorphic(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_jit_14_op_elementwise_chain_polymorphic_shapes_metal() -> Result<()> {
    let dev = metal_device()?;
    run_14_op_chain_polymorphic(&dev, "metal")
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA driver"]
fn e2e_jit_14_op_elementwise_chain_polymorphic_shapes_cuda() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
    run_14_op_chain_polymorphic(&dev, "cuda")
}

fn run_manual_layernorm_rmsnorm<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let compiler = JitCompiler::new(dev.clone());
    let eps = 1e-5_f32;

    // LayerNorm graph: (x - mean(x)) * rsqrt(mean((x - mean(x))^2) + eps)
    let mut lnb = GraphBuilder::new();
    let x = lnb.input(DType::F32);
    let mu = lnb.reduce_last(GraphReduceOp::Mean, x, true);
    let centered = lnb.sub(x, mu);
    let sq = lnb.square(centered);
    let var = lnb.reduce_last(GraphReduceOp::Mean, sq, true);
    let var_eps = lnb.affine(var, 1.0, eps);
    let inv_std = lnb.unary(GraphUnaryOp::Rsqrt, var_eps);
    let ln_out = lnb.mul(centered, inv_std);
    let ln_comp = compiler.compile(&lnb.finish(vec![ln_out]))?;

    // RMSNorm graph: x * rsqrt(mean(x^2) + eps)
    let mut rmsb = GraphBuilder::new();
    let rx = rmsb.input(DType::F32);
    let rsq = rmsb.square(rx);
    let rmean = rmsb.reduce_last(GraphReduceOp::Mean, rsq, true);
    let rmean_eps = rmsb.affine(rmean, 1.0, eps);
    let rinv = rmsb.unary(GraphUnaryOp::Rsqrt, rmean_eps);
    let rms_out = rmsb.mul(rx, rinv);
    let rms_comp = compiler.compile(&rmsb.finish(vec![rms_out]))?;

    let misses_after_compile = compiler.stats().cache_misses;
    for &(r, c) in &[(4, 16), (8, 32), (13, 29)] {
        let xv = det_sin(r * c, 0.17, 2.0, 0.3);
        let xt = Tensor::from_slice_f32(dev, &xv, [r, c])?;

        // LayerNorm parity
        let jit_ln = ln_comp.run(&[&xt])?.remove(0);
        let mu_e = xt.mean_dim(-1, true)?;
        let c_e = xt.sub(&mu_e)?;
        let var_e = c_e.square()?.mean_dim(-1, true)?;
        let eager_ln = c_e.mul(&var_e.affine(1.0, eps)?.rsqrt()?)?;
        assert_parity(
            &format!("{label}:layernorm_{r}x{c}"),
            &jit_ln.to_vec_f32()?,
            &eager_ln.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;

        // RMSNorm parity
        let jit_rms = rms_comp.run(&[&xt])?.remove(0);
        let eager_rms = xt.mul(&xt.square()?.mean_dim(-1, true)?.affine(1.0, eps)?.rsqrt()?)?;
        assert_parity(
            &format!("{label}:rmsnorm_{r}x{c}"),
            &jit_rms.to_vec_f32()?,
            &eager_rms.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    assert_eq!(compiler.stats().cache_misses, misses_after_compile);
    Ok(())
}

#[test]
fn e2e_jit_manual_layernorm_and_rmsnorm_graph_parity_cpu() -> Result<()> {
    let dev = cpu_device()?;
    run_manual_layernorm_rmsnorm(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_jit_manual_layernorm_and_rmsnorm_graph_parity_metal() -> Result<()> {
    let dev = metal_device()?;
    run_manual_layernorm_rmsnorm(&dev, "metal")
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA driver"]
fn e2e_jit_manual_layernorm_and_rmsnorm_graph_parity_cuda() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
    run_manual_layernorm_rmsnorm(&dev, "cuda")
}

fn run_fused_reduce_broadcast_keepdim<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let compiler = JitCompiler::new(dev.clone());
    for &op in &[
        GraphReduceOp::Sum,
        GraphReduceOp::Mean,
        GraphReduceOp::Max,
        GraphReduceOp::LogSumExp,
    ] {
        for &keepdim in &[false, true] {
            let mut gb = GraphBuilder::new();
            let x = gb.input(DType::F32);
            let row_bias = gb.input(DType::F32); // [..., 1] broadcast against [..., cols]
            let shifted = gb.add(x, row_bias);
            let act = gb.silu(shifted);
            let red = gb.reduce_last(op, act, keepdim);
            let compiled = compiler.compile(&gb.finish(vec![red]))?;
            assert_eq!(compiled.plan().stages.len(), 1);
            assert!(matches!(
                compiled.plan().stages[0],
                FusedStage::Fused(ref s) if matches!(s.kind, FusedKernelKind::ElementwiseReduceLast { .. })
            ));

            for &(rows, cols) in &[(4, 16), (8, 32), (13, 29), (5, 300)] {
                let xt = Tensor::from_slice_f32(
                    dev,
                    &det_sin(rows * cols, 0.023, 1.5, 0.0),
                    [rows, cols],
                )?;
                let bt = Tensor::from_slice_f32(dev, &det_cos(rows, 0.31, 0.4, 0.1), [rows, 1])?;
                let jit_out = compiled.run(&[&xt, &bt])?.remove(0);

                let expected_dims: Vec<usize> = if keepdim { vec![rows, 1] } else { vec![rows] };
                assert_eq!(jit_out.dims(), expected_dims.as_slice());

                let mid = xt.add(&bt)?.silu()?;
                let eager_out = match op {
                    GraphReduceOp::Sum => mid.sum_dim(-1, keepdim)?,
                    GraphReduceOp::Mean => mid.mean_dim(-1, keepdim)?,
                    GraphReduceOp::Max => mid.max_dim(-1, keepdim)?,
                    GraphReduceOp::LogSumExp => mid.logsumexp(-1, keepdim)?,
                };
                assert_parity(
                    &format!("{label}:red_{op:?}_kd{keepdim}_{rows}x{cols}"),
                    &jit_out.to_vec_f32()?,
                    &eager_out.to_vec_f32()?,
                    reduce_tol(),
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn e2e_jit_fused_reduce_sum_mean_max_lse_keepdim_and_broadcast_cpu() -> Result<()> {
    let dev = cpu_device()?;
    run_fused_reduce_broadcast_keepdim(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_jit_fused_reduce_sum_mean_max_lse_keepdim_and_broadcast_metal() -> Result<()> {
    let dev = metal_device()?;
    run_fused_reduce_broadcast_keepdim(&dev, "metal")
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA driver"]
fn e2e_jit_fused_reduce_sum_mean_max_lse_keepdim_and_broadcast_cuda() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
    run_fused_reduce_broadcast_keepdim(&dev, "cuda")
}

#[test]
fn e2e_jit_all_unary_and_binary_op_variants_parity_cpu() -> Result<()> {
    let dev = cpu_device()?;
    let compiler = JitCompiler::new(dev.clone());

    let shapes: &[&[usize]] = &[&[4, 16], &[13, 29]];
    let unaries = [
        GraphUnaryOp::Neg,
        GraphUnaryOp::Abs,
        GraphUnaryOp::Exp,
        GraphUnaryOp::Log,
        GraphUnaryOp::Sqrt,
        GraphUnaryOp::Rsqrt,
        GraphUnaryOp::Sin,
        GraphUnaryOp::Cos,
        GraphUnaryOp::Tanh,
        GraphUnaryOp::Sigmoid,
        GraphUnaryOp::Silu,
        GraphUnaryOp::Gelu,
        GraphUnaryOp::Relu,
        GraphUnaryOp::Softplus,
        GraphUnaryOp::Recip,
        GraphUnaryOp::Square,
        GraphUnaryOp::Clamp { min: 0.4, max: 1.4 },
        GraphUnaryOp::Affine {
            scale: 1.75,
            bias: -0.35,
        },
    ];
    for op in unaries {
        let mut gb = GraphBuilder::new();
        let x = gb.input(DType::F32);
        let y = gb.unary(op, x);
        let comp = compiler.compile(&gb.finish(vec![y]))?;
        for &dims in shapes {
            let n: usize = dims.iter().product();
            // Positive values in [0.3, 2.1] so Log/Sqrt/Rsqrt/Recip are well-conditioned.
            let xv = det_sin(n, 0.13, 0.9, 1.2);
            let xt = Tensor::from_slice_f32(&dev, &xv, dims)?;
            let jit_y = comp.run(&[&xt])?.remove(0);
            let eager_y = match op {
                GraphUnaryOp::Neg => xt.neg()?,
                GraphUnaryOp::Abs => xt.abs()?,
                GraphUnaryOp::Exp => xt.exp()?,
                GraphUnaryOp::Log => xt.log()?,
                GraphUnaryOp::Sqrt => xt.sqrt()?,
                GraphUnaryOp::Rsqrt => xt.rsqrt()?,
                GraphUnaryOp::Sin => xt.sin()?,
                GraphUnaryOp::Cos => xt.cos()?,
                GraphUnaryOp::Tanh => xt.tanh()?,
                GraphUnaryOp::Sigmoid => xt.sigmoid()?,
                GraphUnaryOp::Silu => xt.silu()?,
                GraphUnaryOp::Gelu => xt.gelu()?,
                GraphUnaryOp::Relu => xt.relu()?,
                GraphUnaryOp::Softplus => xt.softplus()?,
                GraphUnaryOp::Recip => xt.recip()?,
                GraphUnaryOp::Square => xt.square()?,
                GraphUnaryOp::Clamp { min, max } => xt.clamp(min, max)?,
                GraphUnaryOp::Affine { scale, bias } => xt.affine(scale, bias)?,
            };
            assert_parity(
                &format!("unary_{op:?}_{dims:?}"),
                &jit_y.to_vec_f32()?,
                &eager_y.to_vec_f32()?,
                ParityTolerance::FP32_STRICT,
            )?;
        }
    }

    let binaries = [
        GraphBinaryOp::Add,
        GraphBinaryOp::Sub,
        GraphBinaryOp::Mul,
        GraphBinaryOp::Div,
        GraphBinaryOp::Max,
        GraphBinaryOp::Min,
    ];
    for op in binaries {
        let mut gb = GraphBuilder::new();
        let a = gb.input(DType::F32);
        let b = gb.input(DType::F32);
        let y = gb.binary(op, a, b);
        let comp = compiler.compile(&gb.finish(vec![y]))?;
        let at = Tensor::from_slice_f32(&dev, &det_sin(128, 0.09, 1.5, 0.2), [8, 16])?;
        let bt = Tensor::from_slice_f32(&dev, &det_cos(128, 0.11, 0.7, 1.5), [8, 16])?;
        let jit_y = comp.run(&[&at, &bt])?.remove(0);
        let eager_y = match op {
            GraphBinaryOp::Add => at.add(&bt)?,
            GraphBinaryOp::Sub => at.sub(&bt)?,
            GraphBinaryOp::Mul => at.mul(&bt)?,
            GraphBinaryOp::Div => at.div(&bt)?,
            GraphBinaryOp::Max => at.maximum(&bt)?,
            GraphBinaryOp::Min => at.minimum(&bt)?,
        };
        assert_parity(
            &format!("binary_{op:?}"),
            &jit_y.to_vec_f32()?,
            &eager_y.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    Ok(())
}

#[test]
fn e2e_jit_deep_16_op_fused_chain_with_reduce_tail_cpu() -> Result<()> {
    let dev = cpu_device()?;
    let compiler = JitCompiler::new(dev.clone());

    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let y = gb.input(DType::F32);
    let n1 = gb.add(x, y);
    let n2 = gb.sub(x, y);
    let n3 = gb.silu(n1);
    let n4 = gb.gelu(n2);
    let n5 = gb.mul(n3, n4);
    let n6 = gb.affine(n5, 0.8, 0.2);
    let n7 = gb.tanh(n6);
    let n8 = gb.sigmoid(n7);
    let n9 = gb.square(n8);
    let n10 = gb.relu(n1);
    let n11 = gb.add(n9, n10);
    let n12 = gb.affine(n11, 0.5, 1.0);
    let n13 = gb.unary(GraphUnaryOp::Sqrt, n12);
    let n14 = gb.unary(GraphUnaryOp::Log, n13);
    let n15 = gb.unary(GraphUnaryOp::Exp, n14);
    let out = gb.reduce_last(GraphReduceOp::Sum, n15, false);
    let comp = compiler.compile(&gb.finish(vec![out]))?;
    assert_eq!(comp.plan().stages.len(), 1);
    assert_eq!(comp.plan().original_op_count, 16);
    assert_eq!(comp.plan().fusion_ratio(), 16.0);

    for &(r, c) in &[(4, 16), (8, 32), (13, 29), (7, 513)] {
        let xt = Tensor::from_slice_f32(&dev, &det_sin(r * c, 0.017, 1.0, 0.1), [r, c])?;
        let yt = Tensor::from_slice_f32(&dev, &det_cos(r * c, 0.029, 0.9, -0.1), [r, c])?;
        let jit_r = comp.run(&[&xt, &yt])?.remove(0);

        let e1 = xt.add(&yt)?;
        let e2 = xt.sub(&yt)?;
        let e9 = e1
            .silu()?
            .mul(&e2.gelu()?)?
            .affine(0.8, 0.2)?
            .tanh()?
            .sigmoid()?
            .square()?;
        let eager_r = e9
            .add(&e1.relu()?)?
            .affine(0.5, 1.0)?
            .sqrt()?
            .log()?
            .exp()?
            .sum_dim(-1, false)?;
        assert_parity(
            &format!("chain16_reduce_{r}x{c}"),
            &jit_r.to_vec_f32()?,
            &eager_r.to_vec_f32()?,
            reduce_tol(),
        )?;
    }
    assert_eq!(compiler.stats().cache_misses, 1);
    Ok(())
}

#[test]
fn e2e_jit_softmax_log_softmax_and_matmul_transposes_cpu() -> Result<()> {
    let dev = cpu_device()?;
    let compiler = JitCompiler::new(dev.clone());

    for &(ta, tb, log_mode) in &[
        (false, false, false),
        (false, true, true),
        (true, false, false),
        (true, true, true),
    ] {
        let mut gb = GraphBuilder::new();
        let a = gb.input(DType::F32);
        let b = gb.input(DType::F32);
        let mm = gb.matmul(a, b, ta, tb);
        let sm = gb.softmax_last(mm, log_mode);
        let post = gb.affine(sm, 1.25, -0.1);
        let comp = compiler.compile(&gb.finish(vec![post]))?;
        assert_eq!(comp.plan().stages.len(), 3);

        let (m, k, n) = (6, 10, 12);
        let a_shape = if ta { [k, m] } else { [m, k] };
        let b_shape = if tb { [n, k] } else { [k, n] };
        let at = Tensor::from_slice_f32(&dev, &det_sin(m * k, 0.13, 0.5, 0.0), a_shape)?;
        let bt = Tensor::from_slice_f32(&dev, &det_cos(k * n, 0.17, 0.5, 0.0), b_shape)?;

        let jit_out = comp.run(&[&at, &bt])?.remove(0);
        let mm_e = at.matmul_transposed(&bt, ta, tb)?;
        let sm_e = if log_mode {
            mm_e.log_softmax(-1)?
        } else {
            mm_e.softmax(-1)?
        };
        let eager_out = sm_e.affine(1.25, -0.1)?;
        assert_parity(
            &format!("mm_sm_ta{ta}_tb{tb}_log{log_mode}"),
            &jit_out.to_vec_f32()?,
            &eager_out.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    Ok(())
}

#[test]
fn e2e_jit_bf16_input_auto_promotion_and_zero_numel_edge_case_cpu() -> Result<()> {
    let dev = cpu_device()?;
    let compiler = JitCompiler::new(dev.clone());

    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let y = gb.input(DType::F32);
    let xy = gb.add(x, y);
    let z = gb.silu(xy);
    let r = gb.reduce_last(GraphReduceOp::Max, z, false);
    let comp = compiler.compile(&gb.finish(vec![z, r]))?;

    // BF16 input auto-promotes cleanly to F32
    let x_f32 = Tensor::from_slice_f32(&dev, &det_sin(64, 0.11, 1.0, 0.0), [4, 16])?;
    let x_bf16 = x_f32.to_dtype(DType::BF16)?;
    let y_f32 = Tensor::from_slice_f32(&dev, &det_cos(64, 0.13, 1.0, 0.0), [4, 16])?;
    let outs = comp.run(&[&x_bf16, &y_f32])?;
    assert_eq!(outs[0].dtype(), DType::F32);
    let expected_z = x_bf16.to_dtype(DType::F32)?.add(&y_f32)?.silu()?;
    let expected_r = expected_z.max_dim(-1, false)?;
    assert_parity(
        "bf16_promote_z",
        &outs[0].to_vec_f32()?,
        &expected_z.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "bf16_promote_r",
        &outs[1].to_vec_f32()?,
        &expected_r.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // Zero-element tensor edge case (`[0, 16]`)
    let empty = Tensor::zeros(&dev, [0, 16], DType::F32)?;
    let empty_outs = comp.run(&[&empty, &empty])?;
    assert_eq!(empty_outs[0].dims(), &[0, 16]);
    assert_eq!(empty_outs[0].numel(), 0);
    assert_eq!(empty_outs[1].dims(), &[0]);
    assert_eq!(empty_outs[1].numel(), 0);
    Ok(())
}

// ================================================================================================
// Section 3: Static MemoryPlanner Liveness, Aliasing & Edge Cases
// ================================================================================================

#[test]
fn e2e_memory_planner_deep_chain_aliasing_and_256b_alignment() {
    let mut gb = GraphBuilder::new();
    let mut cur = gb.input(DType::F32);
    let mut sizes = HashMap::new();
    for step in 0..10 {
        let w = gb.input(DType::F32);
        let mm = gb.matmul(cur, w, false, true);
        // Deliberately unaligned byte sizes to test 256B rounding
        sizes.insert(mm, 4096 + step * 37 + 13);
        let sm = gb.softmax_last(mm, false);
        sizes.insert(sm, 4096 + step * 53 + 7);
        cur = sm;
    }
    let plan = build_fusion_plan(&gb.finish(vec![cur]));
    let mem = MemoryPlanner::plan(&plan, &sizes);

    assert!(mem.verify_no_overlap());
    assert_eq!(mem.slots.len(), 20);
    for slot in mem.slots.values() {
        assert_eq!(
            slot.offset_bytes % ARENA_ALIGN,
            0,
            "offset must be 256B aligned"
        );
        assert_eq!(
            slot.size_bytes % ARENA_ALIGN,
            0,
            "size must be 256B aligned"
        );
        assert!(slot.size_bytes >= ARENA_ALIGN);
    }
    assert_eq!(mem.arena_bytes % ARENA_ALIGN, 0);
    assert!(
        mem.compression_ratio() >= 5.0,
        "20-stage sequential chain must achieve >= 5x reuse, got {:.2}x",
        mem.compression_ratio()
    );
}

#[test]
fn e2e_memory_planner_residual_skip_liveness_non_overlap() {
    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let w0 = gb.input(DType::F32);
    let skip = gb.matmul(x, w0, false, false);
    let mut sizes = HashMap::new();
    sizes.insert(skip, 8192);

    let mut cur = skip;
    for _ in 0..6 {
        let w = gb.input(DType::F32);
        let m = gb.matmul(cur, w, false, false);
        sizes.insert(m, 8192);
        let s = gb.softmax_last(m, false);
        sizes.insert(s, 8192);
        cur = s;
    }
    // Final fused stage reads both `cur` and long-lived `skip`
    let joined = gb.add(cur, skip);
    sizes.insert(joined, 8192);

    let plan = build_fusion_plan(&gb.finish(vec![joined]));
    let mem = MemoryPlanner::plan(&plan, &sizes);
    assert!(mem.verify_no_overlap());

    let skip_slot = mem.slots[&skip];
    assert_eq!(skip_slot.def_stage, 0);
    assert_eq!(
        skip_slot.last_use_stage,
        plan.stages.len() - 1,
        "skip tensor must stay live until final residual add stage"
    );
    // Verify no intermediate overlaps skip_slot in memory
    let skip_end = skip_slot.offset_bytes + skip_slot.size_bytes;
    for (&nid, slot) in &mem.slots {
        if nid == skip {
            continue;
        }
        let s_end = slot.offset_bytes + slot.size_bytes;
        let overlaps_mem = slot.offset_bytes < skip_end && skip_slot.offset_bytes < s_end;
        assert!(
            !overlaps_mem,
            "intermediate node {nid:?} overlapped long-lived skip buffer!"
        );
    }
    // Yet the 12 intermediates inside the loop still reuse buffers aggressively
    assert!(mem.compression_ratio() >= 3.0);
}

#[test]
fn e2e_memory_planner_multi_output_stays_live_past_final_stage() {
    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let w1 = gb.input(DType::F32);
    let w2 = gb.input(DType::F32);
    let w3 = gb.input(DType::F32);
    let y1 = gb.matmul(x, w1, false, false);
    let y2 = gb.matmul(y1, w2, false, false);
    let y3 = gb.matmul(y2, w3, false, false);

    let mut sizes = HashMap::new();
    sizes.insert(y1, 1024);
    sizes.insert(y2, 2048);
    sizes.insert(y3, 4096);

    let plan = build_fusion_plan(&gb.finish(vec![y1, y2, y3]));
    let mem = MemoryPlanner::plan(&plan, &sizes);
    assert!(mem.verify_no_overlap());

    for &out_id in &[y1, y2, y3] {
        assert_eq!(
            mem.slots[&out_id].last_use_stage,
            plan.stages.len(),
            "graph output must stay live past final stage"
        );
    }
    assert_eq!(
        mem.arena_bytes,
        1024 + 2048 + 4096,
        "all 3 simultaneously live outputs must occupy disjoint slices"
    );
}

#[test]
fn e2e_memory_planner_empty_and_single_node_edge_cases() {
    // Pass-through input-only graph -> 0 stages
    let mut gb0 = GraphBuilder::new();
    let x0 = gb0.input(DType::F32);
    let plan0 = build_fusion_plan(&gb0.finish(vec![x0]));
    let mem0 = MemoryPlanner::plan(&plan0, &HashMap::new());
    assert!(mem0.slots.is_empty());
    assert_eq!(mem0.arena_bytes, 0);
    assert_eq!(mem0.naive_bytes, 0);
    assert_eq!(mem0.compression_ratio(), 1.0);
    assert!(mem0.verify_no_overlap());

    // Single-node graph with 0-byte size hint clamps to ARENA_ALIGN (256B)
    let mut gb1 = GraphBuilder::new();
    let x1 = gb1.input(DType::F32);
    let y1 = gb1.silu(x1);
    let plan1 = build_fusion_plan(&gb1.finish(vec![y1]));
    let mut sizes1 = HashMap::new();
    sizes1.insert(y1, 0);
    let mem1 = MemoryPlanner::plan(&plan1, &sizes1);
    assert_eq!(mem1.slots.len(), 1);
    assert_eq!(mem1.slots[&y1].size_bytes, ARENA_ALIGN);
    assert_eq!(mem1.slots[&y1].offset_bytes, 0);
    assert_eq!(mem1.arena_bytes, ARENA_ALIGN);
    assert!(mem1.verify_no_overlap());
}

#[test]
fn e2e_memory_planner_wide_fanout_peak_bounds() {
    // 5 parallel matmul branches all consumed by a final sum chain
    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let mut sizes = HashMap::new();
    let mut branches = Vec::new();
    for i in 0..5 {
        let w = gb.input(DType::F32);
        let b = gb.matmul(x, w, false, false);
        sizes.insert(b, (i + 1) * 1024);
        branches.push(b);
    }
    let mut acc = branches[0];
    for &b in &branches[1..] {
        acc = gb.add(acc, b);
    }
    sizes.insert(acc, 1024);

    let plan = build_fusion_plan(&gb.finish(vec![acc]));
    let mem = MemoryPlanner::plan(&plan, &sizes);
    assert!(mem.verify_no_overlap());
    // All 5 branches are live simultaneously at the final fused add stage: 1+2+3+4+5 = 15 KiB + 1
    // KiB output
    assert!(mem.arena_bytes >= 16 * 1024);
}

// ================================================================================================
// Section 4: Activation checkpoint(), PhiloxState Replay & RematBudgetPlanner
// ================================================================================================

#[test]
fn e2e_checkpoint_nested_and_multi_segment_grad_parity_cpu() -> Result<()> {
    let dev = cpu_device()?;
    let xv = det_sin(6 * 12, 0.13, 0.8, 0.0);
    let w1v = det_cos(12 * 12, 0.07, 0.25, 0.0);
    let w2v = det_sin(12 * 12, 0.11, 0.25, 0.0);
    let w3v = det_cos(12 * 12, 0.19, 0.25, 0.0);

    // Uncheckpointed reference
    let x_ref = Variable::param(Tensor::from_slice_f32(&dev, &xv, [6, 12])?);
    let w1_ref = Variable::param(Tensor::from_slice_f32(&dev, &w1v, [12, 12])?);
    let w2_ref = Variable::param(Tensor::from_slice_f32(&dev, &w2v, [12, 12])?);
    let w3_ref = Variable::param(Tensor::from_slice_f32(&dev, &w3v, [12, 12])?);
    let h1_r = x_ref.linear(&w1_ref, None)?.silu()?;
    let h2_r = h1_r.linear(&w2_ref, None)?.gelu()?.add(&h1_r)?;
    let h3_r = h2_r.linear(&w3_ref, None)?.tanh()?;
    let loss_r = h3_r.square()?.mean_all()?;
    loss_r.backward()?;

    // Nested + sequential checkpointed version
    let x_ck = Variable::param(Tensor::from_slice_f32(&dev, &xv, [6, 12])?);
    let w1_ck = Variable::param(Tensor::from_slice_f32(&dev, &w1v, [12, 12])?);
    let w2_ck = Variable::param(Tensor::from_slice_f32(&dev, &w2v, [12, 12])?);
    let w3_ck = Variable::param(Tensor::from_slice_f32(&dev, &w3v, [12, 12])?);
    let h2_c = checkpoint(&[&x_ck, &w1_ck, &w2_ck], |ins| {
        let h1 = checkpoint(&[&ins[0], &ins[1]], |inner| {
            inner[0].linear(&inner[1], None)?.silu()
        })
        .map_err(|e| tensa_autograd::AutogradError::InvalidGrad(e.to_string()))?;
        h1.linear(&ins[2], None)?.gelu()?.add(&h1)
    })?;
    let h3_c = checkpoint(&[&h2_c, &w3_ck], |ins| ins[0].linear(&ins[1], None)?.tanh())?;
    let loss_c = h3_c.square()?.mean_all()?;
    loss_c.backward()?;

    assert_parity(
        "nested_ck_loss",
        &[loss_c.data().item_f32()?],
        &[loss_r.data().item_f32()?],
        ParityTolerance::FP32_STRICT,
    )?;
    for (name, ck_v, ref_v) in [
        ("dx", &x_ck, &x_ref),
        ("dw1", &w1_ck, &w1_ref),
        ("dw2", &w2_ck, &w2_ref),
        ("dw3", &w3_ck, &w3_ref),
    ] {
        assert_parity(
            &format!("nested_ck_{name}"),
            &ck_v.grad().expect(name).to_vec_f32()?,
            &ref_v.grad().expect(name).to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    Ok(())
}

fn run_checkpoint_philox_rng_replay<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let xv = det_sin(8 * 16, 0.13, 1.0, 0.0);
    let wv = det_cos(16 * 16, 0.09, 0.25, 0.0);

    // Reference uncheckpointed run
    dev.manual_seed(0xCAFE_BABE_1234);
    let x_ref = Variable::param(Tensor::from_slice_f32(dev, &xv, [8, 16])?);
    let w_ref = Variable::param(Tensor::from_slice_f32(dev, &wv, [16, 16])?);
    let y_ref = x_ref.linear(&w_ref, None)?.silu()?.dropout(0.35, true)?;
    let post_fwd_rng_ref = dev.rng_state();
    let loss_ref = y_ref.square()?.mean_all()?;
    loss_ref.backward()?;
    let after_bwd_draw_ref = Tensor::randn(dev, [4, 4])?.to_vec_f32()?;

    // Checkpointed run under identical seed
    dev.manual_seed(0xCAFE_BABE_1234);
    let x_ck = Variable::param(Tensor::from_slice_f32(dev, &xv, [8, 16])?);
    let w_ck = Variable::param(Tensor::from_slice_f32(dev, &wv, [16, 16])?);
    let y_ck = checkpoint(&[&x_ck, &w_ck], |ins| {
        ins[0].linear(&ins[1], None)?.silu()?.dropout(0.35, true)
    })?;
    let post_fwd_rng_ck = dev.rng_state();
    assert_eq!(
        post_fwd_rng_ck, post_fwd_rng_ref,
        "{label}: forward PhiloxState must advance identically"
    );
    let loss_ck = y_ck.square()?.mean_all()?;
    loss_ck.backward()?;
    assert_eq!(
        dev.rng_state(),
        post_fwd_rng_ck,
        "{label}: backward remat must restore post-forward live PhiloxState"
    );
    let after_bwd_draw_ck = Tensor::randn(dev, [4, 4])?.to_vec_f32()?;

    assert_eq!(
        after_bwd_draw_ck, after_bwd_draw_ref,
        "{label}: downstream RNG draws after checkpoint backward must be bit-exact"
    );
    assert_parity(
        &format!("{label}:philox_y"),
        &y_ck.data().to_vec_f32()?,
        &y_ref.data().to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:philox_dx"),
        &x_ck.grad().expect("x_ck").to_vec_f32()?,
        &x_ref.grad().expect("x_ref").to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:philox_dw"),
        &w_ck.grad().expect("w_ck").to_vec_f32()?,
        &w_ref.grad().expect("w_ref").to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn e2e_checkpoint_philox_rng_replay_preserves_dropout_and_downstream_rng_cpu() -> Result<()> {
    let dev = cpu_device()?;
    run_checkpoint_philox_rng_replay(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_checkpoint_philox_rng_replay_and_grad_parity_metal() -> Result<()> {
    let dev = metal_device()?;
    run_checkpoint_philox_rng_replay(&dev, "metal")
}

#[test]
fn e2e_checkpoint_mixed_requires_grad_and_empty_input_error() -> Result<()> {
    let dev = cpu_device()?;
    let empty_err = checkpoint::<CpuContext, _>(&[], |_| unreachable!()).unwrap_err();
    assert!(matches!(empty_err, GraphError::InvalidGraph(_)));

    let x_frozen = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_sin(16, 0.2, 1.0, 0.0),
        [4, 4],
    )?);
    let w_train = Variable::param(Tensor::from_slice_f32(
        &dev,
        &det_cos(16, 0.3, 0.5, 0.0),
        [4, 4],
    )?);
    let b_frozen = Variable::constant(Tensor::from_slice_f32(&dev, &[0.1, -0.2, 0.3, -0.4], [4])?);

    let y = checkpoint(&[&x_frozen, &w_train, &b_frozen], |ins| {
        ins[0].linear(&ins[1], Some(&ins[2]))?.gelu()
    })?;
    y.square()?.mean_all()?.backward()?;
    assert!(
        x_frozen.grad().is_none(),
        "frozen input must not receive grad"
    );
    assert!(
        b_frozen.grad().is_none(),
        "frozen bias must not receive grad"
    );
    assert!(
        w_train.grad().is_some(),
        "trainable weight must receive grad"
    );

    // Inside `no_grad`, checkpoint produces non-differentiable output with exact forward value
    let y_ng = no_grad(|| {
        checkpoint(&[&x_frozen, &w_train, &b_frozen], |ins| {
            ins[0].linear(&ins[1], Some(&ins[2]))?.gelu()
        })
    })?;
    assert!(!y_ng.requires_grad());
    assert_parity(
        "ck_no_grad_fwd",
        &y_ng.data().to_vec_f32()?,
        &y.data().to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn e2e_remat_budget_planner_greedy_selection_and_boundary_cases() {
    // Empty slice
    let empty = RematBudgetPlanner::plan(&[], 1024);
    assert!(empty.checkpointed_layers.is_empty());
    assert_eq!(empty.uncheckpointed_bytes, 0);
    assert_eq!(empty.projected_bytes, 0);
    assert_eq!(empty.total_recompute_cost, 0.0);

    let layers = vec![
        LayerCost {
            layer_id: 0,
            activation_bytes: 0, // zero-byte layer must be skipped
            recompute_cost: 1.0,
        },
        LayerCost {
            layer_id: 1,
            activation_bytes: 400,
            recompute_cost: 800.0, // 2.0/byte
        },
        LayerCost {
            layer_id: 2,
            activation_bytes: 300,
            recompute_cost: 150.0, // 0.5/byte (cheapest)
        },
        LayerCost {
            layer_id: 3,
            activation_bytes: 300,
            recompute_cost: 300.0, // 1.0/byte (second)
        },
    ];

    // Sufficient budget: 0 checkpointed
    let ample = RematBudgetPlanner::plan(&layers, 1000);
    assert!(ample.checkpointed_layers.is_empty());
    assert_eq!(ample.uncheckpointed_bytes, 1000);
    assert_eq!(ample.projected_bytes, 1000);
    assert_eq!(ample.total_recompute_cost, 0.0);

    // Budget = 450: needs to free >= 550 bytes -> selects layer 2 (300) + layer 3 (300) = 600 freed
    let tight = RematBudgetPlanner::plan(&layers, 450);
    assert_eq!(tight.checkpointed_layers, vec![2, 3]);
    assert_eq!(tight.projected_bytes, 400);
    assert!((tight.total_recompute_cost - 450.0).abs() < 1e-6);

    // Budget = 0: selects all non-zero layers (1, 2, 3) and skips layer 0
    let zero = RematBudgetPlanner::plan(&layers, 0);
    assert_eq!(zero.checkpointed_layers, vec![1, 2, 3]);
    assert_eq!(zero.projected_bytes, 0);
}

// ================================================================================================
// Section 5: AMP (autocast, GradScaler, Fp8DelayedScaler)
// ================================================================================================

#[test]
fn e2e_autocast_nested_scoping_and_policy_matrix() {
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    autocast(AutocastPolicy::Bf16, || {
        assert_eq!(current_autocast(), AutocastPolicy::Bf16);
        autocast(AutocastPolicy::Fp16, || {
            assert_eq!(current_autocast(), AutocastPolicy::Fp16);
            {
                let _g = AutocastGuard::enter(AutocastPolicy::Fp8E4M3);
                assert_eq!(current_autocast(), AutocastPolicy::Fp8E4M3);
            }
            assert_eq!(current_autocast(), AutocastPolicy::Fp16);
        });
        assert_eq!(current_autocast(), AutocastPolicy::Bf16);
    });
    assert_eq!(current_autocast(), AutocastPolicy::Off);

    // Exhaustive matrix of (policy, op_class, input_dtype) -> expected target_dtype
    let cases = [
        (
            AutocastPolicy::Off,
            AmpOpClass::MatrixCompute,
            DType::F32,
            DType::F32,
        ),
        (
            AutocastPolicy::Off,
            AmpOpClass::NumericSensitive,
            DType::BF16,
            DType::BF16,
        ),
        (
            AutocastPolicy::Bf16,
            AmpOpClass::MatrixCompute,
            DType::F32,
            DType::BF16,
        ),
        (
            AutocastPolicy::Bf16,
            AmpOpClass::NumericSensitive,
            DType::BF16,
            DType::F32,
        ),
        (
            AutocastPolicy::Bf16,
            AmpOpClass::Promote,
            DType::F16,
            DType::F16,
        ),
        (
            AutocastPolicy::Fp16,
            AmpOpClass::MatrixCompute,
            DType::F32,
            DType::F16,
        ),
        (
            AutocastPolicy::Fp16,
            AmpOpClass::NumericSensitive,
            DType::F16,
            DType::F32,
        ),
        (
            AutocastPolicy::Fp8E4M3,
            AmpOpClass::MatrixCompute,
            DType::F32,
            DType::F8E4M3,
        ),
        (
            AutocastPolicy::Fp8E4M3,
            AmpOpClass::NumericSensitive,
            DType::F8E4M3,
            DType::F32,
        ),
    ];
    for (pol, cls, inp, expected) in cases {
        assert_eq!(pol.target_dtype(cls, inp), expected);
    }
}

#[test]
fn e2e_grad_scaler_growth_inf_nan_backoff_and_recovery_cycle_cpu() -> Result<()> {
    let dev = cpu_device()?;
    let mut scaler = GradScaler::new(256.0).with_growth_interval(3);
    assert_eq!(scaler.scale(), 256.0);
    assert_eq!(scaler.skipped_steps(), 0);

    // 2 clean steps -> not yet grown; 3rd clean step -> doubles to 512.0
    scaler.update(false);
    scaler.update(false);
    assert_eq!(scaler.scale(), 256.0);
    scaler.update(false);
    assert_eq!(scaler.scale(), 512.0);

    // Inf, -Inf, and NaN gradients must all be caught by unscale_and_check
    for &bad in &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let ok_t = Tensor::from_slice_f32(&dev, &[512.0, -512.0], [2])?;
        let bad_t = Tensor::from_slice_f32(&dev, &[1.0, bad], [2])?;
        let mut grads = vec![Some(ok_t), None, Some(bad_t)];
        assert!(!scaler.unscale_and_check(&mut grads)?);
    }

    // Backoff halves scale, resets growth tracker, increments skipped_steps
    scaler.update(true);
    assert_eq!(scaler.scale(), 256.0);
    assert_eq!(scaler.skipped_steps(), 1);

    // Backoff clamps at min_scale = 1.0
    let mut floor_scaler = GradScaler::new(2.0);
    floor_scaler.update(true);
    assert_eq!(floor_scaler.scale(), 1.0);
    floor_scaler.update(true);
    assert_eq!(floor_scaler.scale(), 1.0);
    assert_eq!(floor_scaler.skipped_steps(), 2);

    // Growth clamps at max_scale = 16_777_216.0
    let mut ceil_scaler = GradScaler::new(8_388_608.0).with_growth_interval(1);
    ceil_scaler.update(false);
    assert_eq!(ceil_scaler.scale(), 16_777_216.0);
    ceil_scaler.update(false);
    assert_eq!(ceil_scaler.scale(), 16_777_216.0);

    // Consecutive clean recovery after backoff
    scaler.update(false);
    scaler.update(false);
    scaler.update(false);
    assert_eq!(scaler.scale(), 512.0);

    // Disabled pass-through behavior
    let mut dis = GradScaler::disabled();
    assert_eq!(dis.scale(), 1.0);
    let loss = Variable::param(Tensor::from_slice_f32(&dev, &[2.5], [1])?);
    assert_eq!(dis.scale_loss(&loss)?.data().item_f32()?, 2.5);
    let mut nan_g = vec![Some(Tensor::from_slice_f32(&dev, &[f32::NAN], [1])?)];
    assert!(dis.unscale_and_check(&mut nan_g)?);
    dis.update(true);
    assert_eq!(dis.skipped_steps(), 0);
    assert_eq!(dis.scale(), 1.0);
    Ok(())
}

#[test]
fn e2e_grad_scaler_unscale_math_exactness_across_multiple_grads_cpu() -> Result<()> {
    let dev = cpu_device()?;
    let xv = det_sin(4 * 8, 0.13, 1.0, 0.0);
    let w1v = det_cos(8 * 8, 0.07, 0.3, 0.0);
    let w2v = det_sin(8 * 4, 0.11, 0.3, 0.0);
    let bv = [0.1_f32, -0.2, 0.3, -0.4];

    // Unscaled reference
    let x_ref = Variable::constant(Tensor::from_slice_f32(&dev, &xv, [4, 8])?);
    let w1_r = Variable::param(Tensor::from_slice_f32(&dev, &w1v, [8, 8])?);
    let w2_r = Variable::param(Tensor::from_slice_f32(&dev, &w2v, [4, 8])?);
    let b_r = Variable::param(Tensor::from_slice_f32(&dev, &bv, [4])?);
    let l_r = x_ref
        .linear(&w1_r, None)?
        .silu()?
        .linear(&w2_r, Some(&b_r))?
        .square()?
        .mean_all()?;
    l_r.backward()?;

    // Scaled with GradScaler(2048.0) -> backward -> unscale_and_check
    let scaler = GradScaler::new(2048.0);
    let w1_s = Variable::param(Tensor::from_slice_f32(&dev, &w1v, [8, 8])?);
    let w2_s = Variable::param(Tensor::from_slice_f32(&dev, &w2v, [4, 8])?);
    let b_s = Variable::param(Tensor::from_slice_f32(&dev, &bv, [4])?);
    let l_s = x_ref
        .linear(&w1_s, None)?
        .silu()?
        .linear(&w2_s, Some(&b_s))?
        .square()?
        .mean_all()?;
    scaler.scale_loss(&l_s)?.backward()?;
    let mut grads = vec![w1_s.grad(), w2_s.grad(), b_s.grad()];
    assert!(scaler.unscale_and_check(&mut grads)?);

    for (name, got, want) in [
        (
            "w1",
            grads[0].as_ref().expect("w1"),
            w1_r.grad().expect("w1r"),
        ),
        (
            "w2",
            grads[1].as_ref().expect("w2"),
            w2_r.grad().expect("w2r"),
        ),
        ("b", grads[2].as_ref().expect("b"), b_r.grad().expect("br")),
    ] {
        assert_parity(
            &format!("grad_scaler_unscale_{name}"),
            &got.to_vec_f32()?,
            &want.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    Ok(())
}

#[test]
fn e2e_fp8_delayed_scaler_sliding_window_margin_and_nonfinite_guard() {
    let mut s = Fp8DelayedScaler::new(3, 1); // margin=1 -> divisor = amax * 2
    assert_eq!(s.scale(), 1.0);
    assert_eq!(s.inv_scale(), 1.0);

    // Observe peak 4.0 -> scale = 448 / (4 * 2) = 56.0
    s.observe_amax(4.0);
    assert!((s.scale() - 56.0).abs() < 1e-4);
    assert!((s.scale() * s.inv_scale() - 1.0).abs() < 1e-6);

    // Non-finite and non-positive observations must be ignored without corrupting state
    for &bad in &[0.0, -3.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        s.observe_amax(bad);
        assert!((s.scale() - 56.0).abs() < 1e-4);
    }

    // Two smaller steps keep 4.0 in window of len 3
    s.observe_amax(2.0);
    assert!((s.scale() - 56.0).abs() < 1e-4);
    s.observe_amax(1.0);
    assert!((s.scale() - 56.0).abs() < 1e-4);

    // 4th observation evicts 4.0; window is [2.0, 1.0, 1.0] -> max = 2.0 -> scale = 448 / 4 = 112.0
    s.observe_amax(1.0);
    assert!((s.scale() - 112.0).abs() < 1e-4);

    // Extreme amax clamps scale to [1e-6, 1e6]
    let mut clamp_s = Fp8DelayedScaler::new(1, 0);
    clamp_s.observe_amax(1e-12);
    assert_eq!(clamp_s.scale(), 1e6);
    clamp_s.observe_amax(1e12);
    assert_eq!(clamp_s.scale(), 1e-6);
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_grad_scaler_and_autocast_metal() -> Result<()> {
    let dev = metal_device()?;
    let mut scaler = GradScaler::new(1024.0).with_growth_interval(2);
    let w = Variable::param(Tensor::from_slice_f32(
        &dev,
        &[1.0, -2.0, 3.0, -4.0],
        [2, 2],
    )?);
    let loss = autocast(AutocastPolicy::Fp16, || {
        assert_eq!(current_autocast(), AutocastPolicy::Fp16);
        w.square()?.mean_all()
    })?;
    scaler.scale_loss(&loss)?.backward()?;
    let mut grads = vec![w.grad()];
    assert!(scaler.unscale_and_check(&mut grads)?);
    // d/dw mean(w^2) = 0.5 * w
    assert_parity(
        "metal_unscale",
        &grads[0].as_ref().expect("g").to_vec_f32()?,
        &[0.5, -1.0, 1.5, -2.0],
        ParityTolerance::FP32_STRICT,
    )?;

    let mut bad = vec![Some(Tensor::from_slice_f32(&dev, &[f32::NAN, 1.0], [2])?)];
    assert!(!scaler.unscale_and_check(&mut bad)?);
    scaler.update(true);
    assert_eq!(scaler.scale(), 512.0);
    Ok(())
}

// ================================================================================================
// Section 6: CpuOffloadManager & StepRunner End-to-End Training + Zero Allocator Leak
// ================================================================================================

fn run_cpu_offload_suite<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let mgr = CpuOffloadManager::new(dev.clone());
    assert!(mgr.is_unified_memory());
    assert_eq!(mgr.stats().bytes_offloaded, 0);
    assert_eq!(mgr.stats().bytes_prefetched, 0);

    // 1. Bit-exact F32 roundtrip including non-contiguous transposed tensor
    let raw_f32 = det_sin(12 * 20, 0.137, 2.75, -0.5);
    let live_before = dev.allocator_stats().live_bytes;
    let staged_f32 = {
        let t = Tensor::from_slice_f32(dev, &raw_f32, [12, 20])?;
        let t_t = t.t()?;
        assert!(dev.allocator_stats().live_bytes > live_before);
        mgr.offload(&t_t)?
    };
    assert_eq!(
        dev.allocator_stats().live_bytes,
        live_before,
        "{label}: dropping device tensor after offload must reclaim device live_bytes"
    );
    let reloaded_f32 = mgr.prefetch(&staged_f32)?;
    assert_eq!(reloaded_f32.dims(), &[20, 12]);
    assert_eq!(reloaded_f32.dtype(), DType::F32);
    let expected_t = Tensor::from_slice_f32(dev, &raw_f32, [12, 20])?
        .t()?
        .to_vec_f32()?;
    let got_bits: Vec<u32> = reloaded_f32
        .to_vec_f32()?
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let exp_bits: Vec<u32> = expected_t.into_iter().map(f32::to_bits).collect();
    assert_eq!(
        got_bits, exp_bits,
        "{label}: F32 offload->reload must be bit-exact"
    );

    // 2. BF16 and F16 dtype-preserving roundtrip
    for dt in [DType::BF16, DType::F16] {
        let orig =
            Tensor::from_slice_f32(dev, &det_cos(64, 0.19, 1.5, 0.0), [4, 16])?.to_dtype(dt)?;
        let orig_vals = orig.to_vec_f32()?;
        let off = mgr.offload(&orig)?;
        drop(orig);
        let back = mgr.prefetch(&off)?;
        assert_eq!(back.dtype(), dt);
        assert_eq!(back.dims(), &[4, 16]);
        assert_eq!(
            back.to_vec_f32()?,
            orig_vals,
            "{label}: {dt:?} offload->reload must preserve exact quantized values"
        );
    }

    let st = mgr.stats();
    assert!(st.bytes_offloaded > 0);
    assert_eq!(st.bytes_offloaded, st.bytes_prefetched);
    Ok(())
}

#[test]
fn e2e_cpu_offload_bit_exact_f32_bf16_f16_and_byte_accounting_cpu() -> Result<()> {
    let dev = cpu_device()?;
    run_cpu_offload_suite(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_cpu_offload_bit_exact_and_reclaim_metal() -> Result<()> {
    let dev = metal_device()?;
    run_cpu_offload_suite(&dev, "metal")
}

fn run_step_runner_training_and_leak_check<B: PrimBackend>(
    dev: &Device<B>,
    label: &str,
) -> Result<()> {
    assert_eq!(dev.allocator_stats().live_bytes, 0);

    {
        let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, Some(1.0))
            .with_scaler(GradScaler::new(256.0).with_growth_interval(4));

        let x = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_sin(6 * 8, 0.17, 1.0, 0.0),
            [6, 8],
        )?);
        let target = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_cos(6 * 4, 0.23, 0.7, 0.2),
            [6, 4],
        )?);
        let mut w1 = Tensor::from_slice_f32(dev, &det_sin(8 * 8, 0.11, 0.35, 0.0), [8, 8])?;
        let mut w2 = Tensor::from_slice_f32(dev, &det_cos(4 * 8, 0.19, 0.35, 0.0), [4, 8])?;

        let mut losses = Vec::new();
        for _ in 0..16 {
            let w1_v = Variable::param(w1.clone());
            let w2_v = Variable::param(w2.clone());
            let tel = runner.run_step(
                &[&w1_v, &w2_v],
                || {
                    let h = checkpoint(&[&x, &w1_v], |ins| ins[0].linear(&ins[1], None)?.silu())
                        .map_err(|e| tensa_autograd::AutogradError::InvalidGrad(e.to_string()))?;
                    h.linear(&w2_v, None)?.mse_loss(&target)
                },
                |grads| {
                    if let Some(ref g1) = grads[0] {
                        w1 = w1.sub(&g1.mul_scalar(0.2)?)?;
                    }
                    if let Some(ref g2) = grads[1] {
                        w2 = w2.sub(&g2.mul_scalar(0.2)?)?;
                    }
                    Ok(())
                },
            )?;
            assert!(
                !tel.skipped_overflow,
                "{label}: clean step must not overflow"
            );
            assert!(tel.grad_norm.is_finite() && tel.grad_norm > 0.0);
            assert!(tel.peak_live_bytes > 0);
            losses.push(tel.loss);
        }

        // Loss decreases monotonically across all 16 steps and drops below 0.15 * initial
        for w in losses.windows(2) {
            assert!(
                w[1] <= w[0] + 1e-5,
                "{label}: expected monotonic loss decrease, saw {:.6} -> {:.6}",
                w[0],
                w[1]
            );
        }
        assert!(
            *losses.last().unwrap() < losses[0] * 0.15,
            "{label}: expected sharp convergence ({:.5} -> {:.5})",
            losses[0],
            losses.last().unwrap()
        );
        // After 16 clean steps with growth_interval=4, scale grew 4 times (256 -> 4096)
        assert_eq!(runner.scaler().scale(), 4096.0);
    }

    // Zero leaked allocator bytes after training scope exits!
    dev.trim_cache();
    assert_eq!(
        dev.allocator_stats().live_bytes,
        0,
        "{label}: allocator must report zero leaked bytes after StepRunner training"
    );
    Ok(())
}

#[test]
fn e2e_step_runner_monotonic_loss_decrease_grad_clip_and_zero_leak_cpu() -> Result<()> {
    let dev = cpu_device()?;
    run_step_runner_training_and_leak_check(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_step_runner_training_convergence_and_zero_leak_metal() -> Result<()> {
    let dev = metal_device()?;
    run_step_runner_training_and_leak_check(&dev, "metal")
}

#[test]
fn e2e_step_runner_skips_optimizer_on_injected_overflow_and_recovers_cpu() -> Result<()> {
    let dev = cpu_device()?;
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, Some(2.0))
        .with_scaler(GradScaler::new(1024.0).with_growth_interval(2));

    let mut w = Tensor::from_slice_f32(&dev, &[2.0, -1.5, 1.0, -2.5], [2, 2])?;
    let target = Variable::constant(Tensor::from_slice_f32(&dev, &[0.0; 4], [2, 2])?);

    // Step 0: clean step
    let mut optim_calls = 0_usize;
    let w_v0 = Variable::param(w.clone());
    let t0 = runner.run_step(
        &[&w_v0],
        || w_v0.mse_loss(&target),
        |grads| {
            optim_calls += 1;
            if let Some(ref g) = grads[0] {
                w = w.sub(&g.mul_scalar(0.25)?)?;
            }
            Ok(())
        },
    )?;
    assert!(!t0.skipped_overflow);
    assert_eq!(optim_calls, 1);

    // Step 1: inject FP32 overflow (multiplying by 1e38 makes grad Inf after loss scaling)
    let w_before_overflow = w.to_vec_f32()?;
    let w_v1 = Variable::param(w.clone());
    let t1 = runner.run_step(
        &[&w_v1],
        || w_v1.mul_scalar(1e38)?.mse_loss(&target),
        |_grads| {
            optim_calls += 1;
            Ok(())
        },
    )?;
    assert!(t1.skipped_overflow, "overflow step must be skipped");
    assert_eq!(t1.grad_norm, 0.0);
    assert_eq!(t1.loss_scale, 512.0);
    assert_eq!(
        optim_calls, 1,
        "optim_step closure must NOT be invoked on overflow"
    );
    assert_eq!(
        w.to_vec_f32()?,
        w_before_overflow,
        "weights must remain bit-exact unchanged on skipped step"
    );
    assert_eq!(runner.scaler().skipped_steps(), 1);

    // Steps 2 & 3: consecutive clean steps resume training and recover scale back to 1024.0
    for _ in 0..2 {
        let w_v = Variable::param(w.clone());
        let tel = runner.run_step(
            &[&w_v],
            || w_v.mse_loss(&target),
            |grads| {
                optim_calls += 1;
                if let Some(ref g) = grads[0] {
                    w = w.sub(&g.mul_scalar(0.25)?)?;
                }
                Ok(())
            },
        )?;
        assert!(!tel.skipped_overflow);
    }
    assert_eq!(optim_calls, 3);
    assert_eq!(runner.scaler().scale(), 1024.0);
    Ok(())
}
