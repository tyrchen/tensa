//! Launch ABI and end-to-end parity of JIT-fused kernels.
//!
//! The source tests need no GPU: they parse the emitted CUDA and Metal signatures and compare them
//! with the argument list the runtime binds. The parity suite runs the same fused kernels on CPU,
//! Metal and CUDA against a scalar `f64` reference.
#![forbid(unsafe_code)]

use std::sync::Arc;

use anyhow::{Context, Result};
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::{CUDA_LAUNCH_PARAMS, DType};
use tensa_cpu::CpuContext;
use tensa_graph::{
    FusedKernelSpec, FusedStage, FusedUniforms, Graph, GraphBuilder, GraphReduceOp, GraphUnaryOp,
    JitBackend, JitCompiler, MAX_FUSED_INPUTS, build_fusion_plan, emit_cuda_source, emit_metal_msl,
};
use tensa_tensor::{Device, Tensor};

const REDUCE_OPS: [GraphReduceOp; 4] = [
    GraphReduceOp::Sum,
    GraphReduceOp::Mean,
    GraphReduceOp::Max,
    GraphReduceOp::LogSumExp,
];
const INPUT_COUNTS: [usize; 4] = [1, 2, 3, MAX_FUSED_INPUTS];

/// `None` is the elementwise kind; every other kind is a last-axis reduction.
fn all_kinds() -> Vec<Option<(GraphReduceOp, bool)>> {
    let mut kinds = vec![None];
    for op in REDUCE_OPS {
        kinds.extend([Some((op, false)), Some((op, true))]);
    }
    kinds
}

/// Weight of input `i`; distinct per input so that swapped bindings change the result.
fn weight(i: usize) -> f32 {
    1.0 / (i as f32 + 1.0)
}

/// `sum_i weight(i) * in_i`, optionally reduced over the last axis.
fn weighted_sum_graph(num_inputs: usize, reduce: Option<(GraphReduceOp, bool)>) -> Graph {
    let mut g = GraphBuilder::new();
    let inputs: Vec<_> = (0..num_inputs).map(|_| g.input(DType::F32)).collect();
    let mut acc = g.affine(inputs[0], weight(0), 0.0);
    for (i, &input) in inputs.iter().enumerate().skip(1) {
        let term = g.affine(input, weight(i), 0.0);
        acc = g.add(acc, term);
    }
    let out = match reduce {
        Some((op, keepdim)) => g.reduce_last(op, acc, keepdim),
        None => acc,
    };
    g.finish(vec![out])
}

fn single_fused_spec(graph: &Graph) -> FusedKernelSpec {
    let plan = build_fusion_plan(graph);
    assert_eq!(plan.stages.len(), 1, "graph must fuse into one kernel");
    match &plan.stages[0] {
        FusedStage::Fused(spec) => spec.clone(),
        other => panic!("expected a fused stage, got {other:?}"),
    }
}

/// Parameters of the `tensa_jit_kernel` entry point as `(type, name)`, without qualifiers.
fn cuda_params(source: &str) -> Result<Vec<(String, String)>> {
    let (_, rest) = source
        .split_once("void tensa_jit_kernel(")
        .context("entry point")?;
    let (list, _) = rest.split_once(") {").context("end of parameter list")?;
    list.split(',')
        .map(|param| {
            let tokens: Vec<&str> = param
                .split_whitespace()
                .filter(|t| !matches!(*t, "const" | "__restrict__"))
                .collect();
            let (name, ty) = tokens.split_last().context("empty parameter")?;
            Ok((ty.join(" "), (*name).to_owned()))
        })
        .collect()
}

#[test]
fn test_should_declare_the_cuda_params_the_runtime_packs_for_every_fused_kind() -> Result<()> {
    for kind in all_kinds() {
        for num_inputs in INPUT_COUNTS {
            let spec = single_fused_spec(&weighted_sum_graph(num_inputs, kind));
            assert_eq!(spec.external_inputs.len(), num_inputs);
            let params = cuda_params(&emit_cuda_source(&spec))?;

            // `CommandBatch` packs threads-per-grid and block offset, then slots `0..n` (inputs),
            // `n` (output) and `n + 1` (uniforms).
            let mut expected = vec![
                ("uint3".to_owned(), "tensa_threads_per_grid".to_owned()),
                ("uint3".to_owned(), "tensa_block_offset".to_owned()),
            ];
            expected.extend((0..num_inputs).map(|i| ("float*".to_owned(), format!("in{i}"))));
            expected.push(("float*".to_owned(), "out".to_owned()));
            expected.push(("FusedUniforms".to_owned(), "u".to_owned()));

            assert_eq!(params, expected, "{kind:?} with {num_inputs} inputs");
            assert_eq!(params.len(), CUDA_LAUNCH_PARAMS.len() + num_inputs + 2);
        }
    }
    Ok(())
}

#[test]
fn test_should_bind_metal_buffers_in_slot_order_for_every_fused_kind() {
    for kind in all_kinds() {
        for num_inputs in INPUT_COUNTS {
            let spec = single_fused_spec(&weighted_sum_graph(num_inputs, kind));
            let msl = emit_metal_msl(&spec);
            for i in 0..num_inputs {
                assert!(msl.contains(&format!("device const float* in{i} [[buffer({i})]]")));
            }
            assert!(msl.contains(&format!("device float* out [[buffer({num_inputs})]]")));
            assert!(msl.contains(&format!(
                "constant FusedUniforms& u [[buffer({})]]",
                num_inputs + 1
            )));
            assert_eq!(msl.matches("[[buffer(").count(), num_inputs + 2);
        }
    }
}

#[test]
fn test_should_define_infinity_before_use_in_every_cuda_kernel() -> Result<()> {
    for kind in all_kinds() {
        let spec = single_fused_spec(&weighted_sum_graph(2, kind));
        let source = emit_cuda_source(&spec);
        let first_use = source.find("-INFINITY");
        if let Some(first_use) = first_use {
            let define = source
                .find("#define INFINITY ")
                .with_context(|| format!("{kind:?} uses INFINITY, which NVRTC does not define"))?;
            assert!(define < first_use);
        }
    }
    Ok(())
}

#[test]
fn test_should_keep_uniform_layout_identical_in_rust_and_cuda() {
    assert_eq!(size_of::<FusedUniforms>(), 16);
    assert_eq!(align_of::<FusedUniforms>(), 4);
    let spec = single_fused_spec(&weighted_sum_graph(1, None));
    assert!(
        emit_cuda_source(&spec)
            .contains("struct FusedUniforms { uint count; uint rows; uint cols; uint _pad; };")
    );
}

#[test]
fn test_should_keep_logsumexp_row_max_disjoint_from_sg_buf_in_cuda_and_metal() {
    for keepdim in [false, true] {
        let spec = single_fused_spec(&weighted_sum_graph(
            2,
            Some((GraphReduceOp::LogSumExp, keepdim)),
        ));
        let cuda = emit_cuda_source(&spec);
        assert!(cuda.contains("__shared__ float row_max;"));
        assert!(cuda.contains("row_max = m;"));
        assert!(cuda.contains("float rmax = row_max;"));
        assert!(!cuda.contains("sg_buf[0] = m;"));
        assert!(!cuda.contains("float rmax = sg_buf[0];"));

        let msl = emit_metal_msl(&spec);
        assert!(msl.contains("threadgroup float row_max;"));
        assert!(msl.contains("row_max = m;"));
        assert!(msl.contains("float rmax = row_max;"));
        assert!(!msl.contains("sg_buf[0] = m;"));
        assert!(!msl.contains("float rmax = sg_buf[0];"));
    }
}

/// Positive, input-dependent values, so that sums do not cancel.
fn input_values(len: usize, input: usize) -> Vec<f32> {
    let step = 0.013 * (input as f32 + 1.0);
    (0..len)
        .map(|i| 0.5 + 0.5 * ((i % 4096) as f32 * step).sin())
        .collect()
}

fn reduce_reference(op: GraphReduceOp, row: &[f64]) -> f64 {
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    match op {
        GraphReduceOp::Sum => row.iter().sum(),
        GraphReduceOp::Mean => row.iter().sum::<f64>() / row.len() as f64,
        GraphReduceOp::Max => max,
        GraphReduceOp::LogSumExp => max + row.iter().map(|v| (v - max).exp()).sum::<f64>().ln(),
    }
}

/// Every fused kind with one and several inputs, on shapes around the 256-thread workgroup.
fn run_every_kind<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let tolerance = ParityTolerance {
        max_abs_err: 5e-3,
        min_cosine_sim: 0.999_99,
        max_relative_l2: Some(1e-5),
    };
    let compiler = JitCompiler::new(dev.clone());
    for kind in all_kinds() {
        for num_inputs in INPUT_COUNTS {
            let compiled = compiler.compile(&weighted_sum_graph(num_inputs, kind))?;
            for [rows, cols] in [[1, 1], [3, 31], [5, 255], [2, 256], [7, 257], [300, 1000]] {
                let values: Vec<Vec<f32>> = (0..num_inputs)
                    .map(|i| input_values(rows * cols, i))
                    .collect();
                let tensors = values
                    .iter()
                    .map(|v| Tensor::from_slice_f32(dev, v, [rows, cols]))
                    .collect::<Result<Vec<_>, _>>()?;
                let out = compiled.run(&tensors.iter().collect::<Vec<_>>())?.remove(0);

                let mixed: Vec<f64> = (0..rows * cols)
                    .map(|e| {
                        values
                            .iter()
                            .enumerate()
                            .map(|(i, v)| f64::from(weight(i)) * f64::from(v[e]))
                            .sum()
                    })
                    .collect();
                let (expected, dims): (Vec<f32>, Vec<usize>) = match kind {
                    None => (mixed.iter().map(|&v| v as f32).collect(), vec![rows, cols]),
                    Some((op, keepdim)) => (
                        mixed
                            .chunks(cols)
                            .map(|row| reduce_reference(op, row) as f32)
                            .collect(),
                        if keepdim { vec![rows, 1] } else { vec![rows] },
                    ),
                };
                assert_eq!(out.dims(), dims.as_slice());
                assert_parity(
                    &format!("{label}:{kind:?}_{num_inputs}in_{rows}x{cols}"),
                    &out.to_vec_f32()?,
                    &expected,
                    tolerance,
                )?;
            }
        }
    }
    Ok(())
}

/// The 8-op chain of `tensa_vs_pytorch_bench` against a scalar reference and the eager ops.
fn run_8_op_chain<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let mut g = GraphBuilder::new();
    let x = g.input(DType::F32);
    let y = g.input(DType::F32);
    let scaled = g.affine(x, 1.1, 0.0);
    let shifted = g.add(scaled, y);
    let gated = g.silu(shifted);
    let half_y = g.affine(y, 0.5, 0.0);
    let diff = g.sub(x, half_y);
    let gate = g.sigmoid(diff);
    let prod = g.mul(gated, gate);
    let abs_x = g.unary(GraphUnaryOp::Abs, x);
    let neg_abs = g.unary(GraphUnaryOp::Neg, abs_x);
    let tail = g.unary(GraphUnaryOp::Exp, neg_abs);
    let out = g.add(prod, tail);
    let compiled = JitCompiler::new(dev.clone()).compile(&g.finish(vec![out]))?;
    assert_eq!(compiled.plan().stages.len(), 1);

    for n in [1_usize, 7, 255, 256, 257, 1000, 65_537, 1_048_576] {
        let xv: Vec<f32> = input_values(n, 0).iter().map(|v| 4.0 * v - 2.0).collect();
        let yv: Vec<f32> = input_values(n, 1).iter().map(|v| 3.0 * v - 1.5).collect();
        let xt = Tensor::from_slice_f32(dev, &xv, [n])?;
        let yt = Tensor::from_slice_f32(dev, &yv, [n])?;
        let fused = compiled.run(&[&xt, &yt])?.remove(0).to_vec_f32()?;

        let reference: Vec<f32> = xv
            .iter()
            .zip(&yv)
            .map(|(&x, &y)| {
                let (x, y) = (f64::from(x), f64::from(y));
                let s = 1.1 * x + y;
                let gated = s / (1.0 + (-s).exp());
                let gate = 1.0 / (1.0 + (0.5 * y - x).exp());
                (gated * gate + (-x.abs()).exp()) as f32
            })
            .collect();
        assert_parity(
            &format!("{label}:chain8_reference_{n}"),
            &fused,
            &reference,
            ParityTolerance::FP32_STRICT,
        )?;

        let eager = xt
            .affine(1.1, 0.0)?
            .add(&yt)?
            .silu()?
            .mul(&xt.sub(&yt.affine(0.5, 0.0)?)?.sigmoid()?)?
            .add(&xt.abs()?.neg()?.exp()?)?;
        assert_parity(
            &format!("{label}:chain8_eager_{n}"),
            &fused,
            &eager.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    Ok(())
}

#[test]
fn test_should_run_fused_kernels_with_parity_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    run_8_op_chain(&dev, "cpu")?;
    run_every_kind(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_run_fused_kernels_with_parity_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    run_8_op_chain(&dev, "metal")?;
    run_every_kind(&dev, "metal")
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA driver"]
fn test_should_run_fused_8_op_chain_with_parity_on_cuda() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
    run_8_op_chain(&dev, "cuda")
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA driver"]
fn test_should_run_every_fused_kind_with_parity_on_cuda() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
    run_every_kind(&dev, "cuda")
}
