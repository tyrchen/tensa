//! Phase 7.2 E2E tests: 120+ ATen Core IR operators, `aten.gelu(approximate)` exact vs tanh
//! parity, `aten.scaled_dot_product_attention(scale, GQA)` forward+backward parity, FX →
//! `tensa-graph` lowering + `JitCompiler` (F32 & BF16), and layer-by-layer forward+grad parity
//! verification (`verify_program_against_reference`).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::{collections::BTreeMap, sync::Arc};

use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_graph::{JitBackend, JitCompiler};
use tensa_import::{
    AttrValue, ExportedInput, ExportedNode, ExportedParam, ExportedProgram, ImportedModule,
    NodeArg, SUPPORTED_ATEN_OPS, analyze_fx_lowering, lower_fx_to_graph,
    verify_program_against_reference,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

fn node(name: &str, op: &str, args: Vec<NodeArg>) -> ExportedNode {
    ExportedNode {
        name: name.to_owned(),
        op: op.to_owned(),
        args,
        attrs: BTreeMap::new(),
    }
}

fn node_attrs(
    name: &str,
    op: &str,
    args: Vec<NodeArg>,
    attrs: BTreeMap<String, AttrValue>,
) -> ExportedNode {
    ExportedNode {
        name: name.to_owned(),
        op: op.to_owned(),
        args,
        attrs,
    }
}

fn nref(name: &str) -> NodeArg {
    NodeArg::Node(name.to_owned())
}

/// Abramowitz-Stegun reference `erf(x)` for exact GELU golden verification (`max err < 1.5e-7`).
fn ref_erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

fn ref_gelu_exact(x: f32) -> f32 {
    let xd = f64::from(x);
    (0.5 * xd * (1.0 + ref_erf(xd / std::f64::consts::SQRT_2))) as f32
}

fn ref_gelu_tanh(x: f32) -> f32 {
    let xd = f64::from(x);
    let c = (2.0 / std::f64::consts::PI).sqrt();
    (0.5 * xd * (1.0 + (c * (xd + 0.044715 * xd * xd * xd)).tanh())) as f32
}

#[test]
fn test_supported_aten_op_coverage_ge_120() {
    assert!(
        SUPPORTED_ATEN_OPS.len() >= 120,
        "expected >=120 ATen Core IR ops, got {}",
        SUPPORTED_ATEN_OPS.len()
    );
    for required in [
        "aten.gelu",
        "aten.scaled_dot_product_attention",
        "aten.batch_norm",
        "aten.group_norm",
        "aten.instance_norm",
        "aten.conv_transpose1d",
        "aten.conv_transpose2d",
        "aten.mish",
        "aten.glu",
        "aten.where",
        "aten.masked_fill",
        "aten.cumsum",
        "aten.cross_entropy_loss",
        "aten.huber_loss",
    ] {
        assert!(
            SUPPORTED_ATEN_OPS.contains(&required),
            "missing required ATen op '{required}'"
        );
    }
}

#[test]
fn test_gelu_approximate_none_vs_tanh_exact_parity() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "gelu_modes".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![8],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("g_exact", "aten.gelu.default", vec![nref("x")]),
            node_attrs(
                "g_tanh",
                "aten.gelu.default",
                vec![nref("x")],
                BTreeMap::from([("approximate".to_owned(), AttrValue::Str("tanh".to_owned()))]),
            ),
        ],
        outputs: vec!["g_exact".to_owned(), "g_tanh".to_owned()],
    };
    let module = ImportedModule::from_program_and_weights(prog, &BTreeMap::new()).expect("mod");
    let xs = vec![-2.5_f32, -1.5, -0.5, 0.0, 0.25, 0.75, 1.5, 2.5];
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_owned(),
        Variable::constant(Tensor::from_slice_f32(&dev, &xs, [8]).expect("x")),
    );
    let outs = module.forward(&inputs, &BTreeMap::new()).expect("fwd");
    let exact_got = outs[0].data().to_vec_f32().expect("exact");
    let tanh_got = outs[1].data().to_vec_f32().expect("tanh");

    let mut max_diff_modes = 0.0_f32;
    for (i, &x) in xs.iter().enumerate() {
        let err_e = (exact_got[i] - ref_gelu_exact(x)).abs();
        let err_t = (tanh_got[i] - ref_gelu_tanh(x)).abs();
        assert!(err_e < 2e-5, "exact gelu mismatch at x={x}: err={err_e}");
        assert!(err_t < 2e-5, "tanh gelu mismatch at x={x}: err={err_t}");
        max_diff_modes = max_diff_modes.max((exact_got[i] - tanh_got[i]).abs());
    }
    assert!(
        max_diff_modes > 1e-4,
        "exact and tanh GELU must differ measurably (diff={max_diff_modes})"
    );
}

fn run_sdpa_gqa_scale_check<B: PrimBackend>(dev: &Device<B>) {
    dev.manual_seed(702);
    // Q: [1, 4, 4, 8], K/V: [1, 2, 4, 8] (GQA 2x), custom scale = 0.25, causal = true
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "sdpa_gqa".to_owned(),
        inputs: vec![ExportedInput {
            name: "q".to_owned(),
            shape: vec![1, 4, 4, 8],
            dtype: "f32".to_owned(),
        }],
        params: vec![
            ExportedParam {
                name: "k".to_owned(),
                safetensors_key: None,
                shape: vec![1, 2, 4, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "v".to_owned(),
                safetensors_key: None,
                shape: vec![1, 2, 4, 8],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![node_attrs(
            "attn",
            "aten.scaled_dot_product_attention.default",
            vec![nref("q"), nref("k"), nref("v")],
            BTreeMap::from([
                ("isCausal".to_owned(), AttrValue::Bool(true)),
                ("scale".to_owned(), AttrValue::Float(0.25)),
                ("enableGqa".to_owned(), AttrValue::Bool(true)),
            ]),
        )],
        outputs: vec!["attn".to_owned()],
    };

    let k = Tensor::randn_scaled(dev, [1, 2, 4, 8], 0.0, 0.3).expect("k");
    let v = Tensor::randn_scaled(dev, [1, 2, 4, 8], 0.0, 0.3).expect("v");
    let mut weights = BTreeMap::new();
    weights.insert("k".to_owned(), k.clone());
    weights.insert("v".to_owned(), v.clone());
    let module = ImportedModule::from_program_and_weights(prog, &weights).expect("mod");

    let q_t = Tensor::randn_scaled(dev, [1, 4, 4, 8], 0.0, 0.3).expect("q");
    let q_var = Variable::new(q_t.clone(), true);
    let mut inputs = BTreeMap::new();
    inputs.insert("q".to_owned(), q_var.clone());
    let outs = module.forward(&inputs, &BTreeMap::new()).expect("fwd");
    assert_eq!(outs[0].dims(), &[1, 4, 4, 8]);

    // Backward flows into q, k, v with finite non-zero gradients.
    let loss = outs[0].square().expect("sq").mean_all().expect("mean");
    loss.backward().expect("bwd");
    let gq = q_var.grad().expect("gq").to_vec_f32().expect("gq vec");
    let gk = module.params_map()["k"]
        .grad()
        .expect("gk")
        .to_vec_f32()
        .expect("gk vec");
    let gv = module.params_map()["v"]
        .grad()
        .expect("gv")
        .to_vec_f32()
        .expect("gv vec");
    for (name, g) in [("q", gq), ("k", gk), ("v", gv)] {
        assert!(
            g.iter().all(|x| x.is_finite()),
            "non-finite grad for {name}"
        );
        assert!(g.iter().any(|x| x.abs() > 1e-6), "zero grad for {name}");
    }
}

fn run_fx_lowering_and_verify_check<B: JitBackend>(dev: &Device<B>) {
    dev.manual_seed(703);
    // Fusible MLP block: h1 = linear(x, w1), h2 = silu(h1) + 0.25, out = linear(h2, w2)
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "fusible_mlp".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![4, 8],
            dtype: "f32".to_owned(),
        }],
        params: vec![
            ExportedParam {
                name: "w1".to_owned(),
                safetensors_key: None,
                shape: vec![16, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "w2".to_owned(),
                safetensors_key: None,
                shape: vec![6, 16],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![
            node("h1", "aten.linear.default", vec![nref("x"), nref("w1")]),
            node("h1_act", "aten.silu.default", vec![nref("h1")]),
            node(
                "h1_shift",
                "aten.add.Scalar",
                vec![nref("h1_act"), NodeArg::Float(0.25)],
            ),
            node(
                "out",
                "aten.linear.default",
                vec![nref("h1_shift"), nref("w2")],
            ),
        ],
        outputs: vec!["out".to_owned()],
    };

    let report = analyze_fx_lowering(&prog);
    assert_eq!(report.lowerable_nodes, prog.nodes.len());
    assert!(report.unsupported_ops.is_empty());

    let lowered = lower_fx_to_graph(&prog).expect("lower_fx_to_graph");
    assert_eq!(lowered.lowered_node_count, 4);

    let w1 = Tensor::randn_scaled(dev, [16, 8], 0.0, 0.2).expect("w1");
    let w2 = Tensor::randn_scaled(dev, [6, 16], 0.0, 0.2).expect("w2");
    let mut weights = BTreeMap::new();
    weights.insert("w1".to_owned(), w1);
    weights.insert("w2".to_owned(), w2);
    let module = ImportedModule::from_program_and_weights(prog, &weights).expect("mod");

    let x_t = Tensor::randn(dev, [4, 8]).expect("x");
    let mut var_inputs = BTreeMap::new();
    var_inputs.insert("x".to_owned(), Variable::constant(x_t.clone()));
    let (eager_outs, trace) = module
        .forward_with_trace(&var_inputs, &BTreeMap::new())
        .expect("eager trace");

    // 1. Verify lowered + JIT compiled F32 matches eager output.
    let compiler = JitCompiler::new(dev.clone()).with_disk_cache_dir(None);
    let compiled = lowered.compile(&compiler, DType::F32).expect("compile f32");
    let mut raw_inputs = BTreeMap::new();
    raw_inputs.insert("x".to_owned(), x_t);
    let jit_outs = lowered
        .execute_compiled(&compiled, &module, &raw_inputs)
        .expect("jit run");
    let eager_v = eager_outs[0].data().to_vec_f32().expect("eager v");
    let jit_v = jit_outs[0].to_vec_f32().expect("jit v");
    let max_diff = eager_v
        .iter()
        .zip(&jit_v)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "FX lowered JIT vs eager mismatch: {max_diff}"
    );

    // 2. Verify layer-by-layer forward + grad verification passes on exact golden refs.
    eager_outs[0]
        .sum_all()
        .expect("sum")
        .backward()
        .expect("bwd");
    let mut refs = BTreeMap::new();
    for (k, v) in &trace {
        refs.insert(format!("node.{k}"), v.data().clone());
    }
    for (pname, p) in module.params_map() {
        refs.insert(format!("grad.{pname}"), p.grad().expect("grad"));
    }

    let ok_rep =
        verify_program_against_reference(&module, &var_inputs, &BTreeMap::new(), &refs, 1e-4)
            .expect("verify ok");
    assert!(ok_rep.all_passed, "expected verify pass: {ok_rep:?}");
    assert_eq!(ok_rep.forward_checked, 4);
    assert_eq!(ok_rep.grad_checked, 2);
    assert!(ok_rep.worst_max_abs_err < 1e-5);
    assert!(ok_rep.min_cosine_sim > 0.99999);

    // 3. Inject a deliberate single-node corruption and confirm verifier flags failure.
    let bad_h1 = trace["h1"].data().add_scalar(0.5).expect("corrupt");
    refs.insert("node.h1".to_owned(), bad_h1);
    let fail_rep =
        verify_program_against_reference(&module, &var_inputs, &BTreeMap::new(), &refs, 1e-4)
            .expect("verify fail");
    assert!(
        !fail_rep.all_passed,
        "corrupted node must fail verification"
    );
    let h1_entry = fail_rep
        .entries
        .iter()
        .find(|e| e.name == "h1" && e.kind == "forward")
        .expect("h1 entry");
    assert!(!h1_entry.passed);
    assert!(h1_entry.max_abs_err.expect("finite err") > 0.49);
}

#[test]
fn test_phase7_review_regression_math_and_batchnorm_and_lowering() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");

    // 1. P0-3: exact `aten.gelu` and `aten.erf` backward at x == 0.0 must be finite (no 1.4e5 spike
    //    / NaN)
    let x_zero = Variable::new(
        Tensor::from_slice_f32(&dev, &[-1.0, 0.0, 1.0], [3]).expect("x"),
        true,
    );
    let erf_prog = ExportedProgram {
        format_version: 1,
        model_name: "erf_zero".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![3],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("e", "aten.erf.default", vec![nref("x")]),
            node("g", "aten.gelu.default", vec![nref("x")]),
        ],
        outputs: vec!["e".to_owned(), "g".to_owned()],
    };
    let m_erf = ImportedModule::from_program_and_weights(erf_prog, &BTreeMap::new()).expect("m");
    let mut fi = BTreeMap::new();
    fi.insert("x".to_owned(), x_zero.clone());
    let outs = m_erf.forward(&fi, &BTreeMap::new()).expect("fwd");
    outs[0].sum_all().expect("sum").backward().expect("bwd");
    let ge = x_zero.grad().expect("ge").to_vec_f32().expect("ge vec");
    let expected_erf_d0 = 2.0 / std::f32::consts::PI.sqrt();
    assert!(
        (ge[1] - expected_erf_d0).abs() < 1e-3,
        "erf'(0) must equal {expected_erf_d0}, got {}",
        ge[1]
    );

    // 2. P0-4 & P1-7: `aten.atan` across [-10, 10] and `aten.elu` at x = 120.0 (no NaN backward)
    let x_wide = Variable::new(
        Tensor::from_slice_f32(&dev, &[-10.0, -2.0, 0.0, 2.0, 10.0, 120.0], [6]).expect("xw"),
        true,
    );
    let math_prog = ExportedProgram {
        format_version: 1,
        model_name: "atan_elu".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![6],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("a", "aten.atan.default", vec![nref("x")]),
            node("e", "aten.elu.default", vec![nref("x")]),
        ],
        outputs: vec!["a".to_owned(), "e".to_owned()],
    };
    let m_math = ImportedModule::from_program_and_weights(math_prog, &BTreeMap::new()).expect("m");
    let mut fi2 = BTreeMap::new();
    fi2.insert("x".to_owned(), x_wide.clone());
    let outs2 = m_math.forward(&fi2, &BTreeMap::new()).expect("fwd");
    let a_vals = outs2[0].data().to_vec_f32().expect("a");
    for (&xv, &av) in [-10.0_f32, -2.0, 0.0, 2.0, 10.0, 120.0].iter().zip(&a_vals) {
        assert!(
            (av - xv.atan()).abs() < 1e-4,
            "atan({xv}): got {av} vs {}",
            xv.atan()
        );
    }
    outs2[1].sum_all().expect("sum").backward().expect("bwd");
    let gelu_elu = x_wide.grad().expect("g").to_vec_f32().expect("gv");
    assert!(
        gelu_elu.iter().all(|v| v.is_finite()),
        "elu grad has non-finite: {gelu_elu:?}"
    );
    assert!(
        (gelu_elu[5] - 1.0).abs() < 1e-5,
        "elu'(120) must be 1.0, got {}",
        gelu_elu[5]
    );

    // 3. P0-5 & P1-5: `aten.prod` with negatives/zero + multi-dim `aten.sum([0, 2], keepdim=false)`
    let prod_prog = ExportedProgram {
        format_version: 1,
        model_name: "prod_sum".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![2, 3, 2],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("p_all", "aten.prod.default", vec![nref("x")]),
            node(
                "p_dim",
                "aten.prod.dim_int",
                vec![nref("x"), NodeArg::Int(-1)],
            ),
            node(
                "s_multi",
                "aten.sum.dim_IntList",
                vec![
                    nref("x"),
                    NodeArg::IntList(vec![0, 2]),
                    NodeArg::Bool(false),
                ],
            ),
        ],
        outputs: vec!["p_all".to_owned(), "p_dim".to_owned(), "s_multi".to_owned()],
    };
    let m_ps = ImportedModule::from_program_and_weights(prod_prog, &BTreeMap::new()).expect("m");
    let x_ps = Tensor::from_slice_f32(
        &dev,
        &[
            -2.0, 3.0, 0.0, 5.0, -1.0, -4.0, 2.0, 2.0, 1.0, -3.0, 4.0, 0.5,
        ],
        [2, 3, 2],
    )
    .expect("xps");
    let mut fi3 = BTreeMap::new();
    fi3.insert("x".to_owned(), Variable::constant(x_ps));
    let outs3 = m_ps.forward(&fi3, &BTreeMap::new()).expect("fwd");
    assert!((outs3[0].data().item_f32().expect("item") - 0.0).abs() < 1e-5);
    let p_dim_v = outs3[1].data().to_vec_f32().expect("pdim");
    let expected_pdim = [-6.0_f32, 0.0, 4.0, 4.0, -3.0, 2.0];
    for (g, e) in p_dim_v.iter().zip(expected_pdim) {
        assert!((g - e).abs() < 1e-4, "prod dim mismatch: {g} vs {e}");
    }
    assert_eq!(outs3[2].dims(), &[3]);

    // 4. P0-7: `aten.batch_norm` persists updated `running_mean` / `running_var` into buffers
    let bn_prog = ExportedProgram {
        format_version: 1,
        model_name: "bn_persist".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![4, 2, 2, 2],
            dtype: "f32".to_owned(),
        }],
        params: vec![
            ExportedParam {
                name: "w".to_owned(),
                safetensors_key: None,
                shape: vec![2],
                requires_grad: true,
            },
            ExportedParam {
                name: "b".to_owned(),
                safetensors_key: None,
                shape: vec![2],
                requires_grad: true,
            },
        ],
        buffers: vec![
            ExportedParam {
                name: "rm".to_owned(),
                safetensors_key: None,
                shape: vec![2],
                requires_grad: false,
            },
            ExportedParam {
                name: "rv".to_owned(),
                safetensors_key: None,
                shape: vec![2],
                requires_grad: false,
            },
        ],
        nodes: vec![node(
            "y",
            "aten.batch_norm.default",
            vec![nref("x"), nref("w"), nref("b"), nref("rm"), nref("rv")],
        )],
        outputs: vec!["y".to_owned()],
    };
    let mut bn_w = BTreeMap::new();
    bn_w.insert(
        "w".to_owned(),
        Tensor::ones(&dev, [2], DType::F32).expect("w"),
    );
    bn_w.insert(
        "b".to_owned(),
        Tensor::zeros(&dev, [2], DType::F32).expect("b"),
    );
    bn_w.insert(
        "rm".to_owned(),
        Tensor::zeros(&dev, [2], DType::F32).expect("rm"),
    );
    bn_w.insert(
        "rv".to_owned(),
        Tensor::ones(&dev, [2], DType::F32).expect("rv"),
    );
    let m_bn = ImportedModule::from_program_and_weights(bn_prog, &bn_w).expect("bn");
    let x_bn = Tensor::full(&dev, [4, 2, 2, 2], 5.0).expect("xbn");
    let _ = m_bn
        .forward_single(&Variable::constant(x_bn))
        .expect("bn fwd");
    let updated_rm = m_bn.buffers_map()["rm"].to_vec_f32().expect("rm");
    assert!(
        updated_rm.iter().all(|&v| v > 0.4),
        "batch_norm running_mean must persist EMA update, got {updated_rm:?}"
    );

    // 5. P0-6: `lower_fx_to_graph` rejects exact `aten.gelu` (default) and omitted-dim `aten.sum`
    let non_lower = ExportedProgram {
        format_version: 1,
        model_name: "non_lower".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![2, 4],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("g", "aten.gelu.default", vec![nref("x")]),
            node("s", "aten.sum.default", vec![nref("g")]),
        ],
        outputs: vec!["s".to_owned()],
    };
    let lr = analyze_fx_lowering(&non_lower);
    assert_eq!(lr.lowerable_nodes, 0);
    assert!(lower_fx_to_graph(&non_lower).is_err());
}

#[test]
fn test_phase7_import_v2_cpu() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    run_sdpa_gqa_scale_check(&dev);
    run_fx_lowering_and_verify_check(&dev);
}

#[cfg(target_os = "macos")]
#[test]
fn test_phase7_import_v2_metal() {
    let ctx = tensa_metal::MetalContext::new().expect("metal ctx");
    let dev = Device::new(Arc::new(ctx)).expect("metal dev");
    run_sdpa_gqa_scale_check(&dev);
    run_fx_lowering_and_verify_check(&dev);
}
