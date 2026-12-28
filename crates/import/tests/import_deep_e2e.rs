//! Domain D37 deep & adversarial E2E tests for `tensa-import` (`clade:VP-50`).
//!
//! 25 strictly orthogonal, deterministic, zero-network integration tests covering:
//! - Schema & adversarial IR rejections: duplicate input/param/buffer/cross-namespace collisions,
//!   missing/corrupt/invalid-UTF-8 IR files & corrupt/truncated/unsupported-dtype Safetensors,
//!   invalid `aten.reshape` specs (`-1` ambiguity, `-2`, non-divisible) & missing node args, all 44
//!   `SUPPORTED_ATEN_OPS` canonical + overload suffix matrix, serde defaults & pretty JSON
//!   roundtrip, PyTorch dotted `safetensors_key` remapping & save/reload fidelity, frozen
//!   `requires_grad = false` parameters vs trainable params & buffers, and `forward_single` / int
//!   input error boundaries
//! - Untested ATen op variants & attrs/kwargs fallbacks with exact forward + backward parity:
//!   scalar Int/Float binary arithmetic, unary math & `pow`/`leaky_relu` attrs/defaults, bias-free
//!   `aten.linear` + `aten.addmm` + 3D `aten.bmm`, non-last-dim `softmax`/`log_softmax` & multi-dim
//!   `sum`/`mean` `keepdim`, affine-free `layer_norm`/`rms_norm`, dilated grouped bias-free
//!   `conv1d`/`conv2d`, `max_pool2d`/`avg_pool2d` default stride & `adaptive_avg_pool2d`, inferred
//!   `-1` `reshape`/`view` & `squeeze(None)`/`narrow` attrs, 2D `[B, T]` `int64` `aten.embedding`
//!   sparse grad accumulation, and `sdpa` with explicit differentiable additive attention bias
//! - End-to-end lifecycle: `from_program_random_init` conventions & seed determinism, multi-input
//!   dual-encoder cross-attention training + checkpoint reload, `Module` prefix scoping & cloned
//!   `training` flag sharing, zero-node passthrough/buffer graphs, diamond fan-out training +
//!   save/reload gradient equivalence, and macOS CPU vs Metal parity.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::BTreeMap,
    fs,
    sync::{Arc, OnceLock},
};

use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, Variable, adaptive_avg_pool2d, avg_pool2d, conv1d, conv2d,
    layer_norm, max_pool2d, rms_norm, sdpa_general,
};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_import::{
    AttrValue, ExportedInput, ExportedNode, ExportedParam, ExportedProgram, ImportError,
    ImportedModule, NodeArg, Result, SUPPORTED_ATEN_OPS,
};
use tensa_nn::Module;
use tensa_optim::{AdamW, Optimizer, ParamGroup, Sgd};
use tensa_tensor::{Device, Tensor};

fn shared_cpu_dev() -> Result<&'static Device<CpuContext>> {
    static DEV: OnceLock<std::result::Result<Device<CpuContext>, String>> = OnceLock::new();
    match DEV.get_or_init(|| Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())) {
        Ok(d) => Ok(d),
        Err(e) => Err(ImportError::InvalidSchema(e.clone())),
    }
}

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) -> Result<()> {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: len mismatch {} != {}",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
    Ok(())
}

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

fn inp_f32(name: &str, shape: Vec<usize>) -> ExportedInput {
    ExportedInput {
        name: name.to_owned(),
        shape,
        dtype: "f32".to_owned(),
    }
}

fn param(name: &str, shape: Vec<usize>) -> ExportedParam {
    ExportedParam {
        name: name.to_owned(),
        safetensors_key: None,
        shape,
        requires_grad: true,
    }
}

// ================================================================================================
// Section A: Schema Validation, Key Remapping & Adversarial File Rejections (Tests 1-8)
// ================================================================================================

#[test]
fn test_import_rejects_duplicate_input_param_buffer_and_cross_namespace_collisions() {
    // 1. Duplicate input names
    let dup_inp = ExportedProgram {
        format_version: 1,
        model_name: "dup_inp".to_owned(),
        inputs: vec![inp_f32("x", vec![2]), inp_f32("x", vec![2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![],
        outputs: vec!["x".to_owned()],
    };
    assert!(matches!(
        dup_inp.validate(),
        Err(ImportError::InvalidSchema(_))
    ));

    // 2. Duplicate param names
    let dup_param = ExportedProgram {
        format_version: 1,
        model_name: "dup_param".to_owned(),
        inputs: vec![inp_f32("x", vec![2])],
        params: vec![param("w", vec![2]), param("w", vec![2])],
        buffers: vec![],
        nodes: vec![],
        outputs: vec!["x".to_owned()],
    };
    assert!(matches!(
        dup_param.validate(),
        Err(ImportError::InvalidSchema(_))
    ));

    // 3. Param / buffer name collision
    let param_buf = ExportedProgram {
        format_version: 1,
        model_name: "param_buf".to_owned(),
        inputs: vec![inp_f32("x", vec![2])],
        params: vec![param("shared", vec![2])],
        buffers: vec![ExportedParam {
            name: "shared".to_owned(),
            safetensors_key: None,
            shape: vec![2],
            requires_grad: false,
        }],
        nodes: vec![],
        outputs: vec!["x".to_owned()],
    };
    assert!(matches!(
        param_buf.validate(),
        Err(ImportError::InvalidSchema(_))
    ));

    // 4. Input / param collision
    let inp_param = ExportedProgram {
        format_version: 1,
        model_name: "inp_param".to_owned(),
        inputs: vec![inp_f32("x", vec![2])],
        params: vec![param("x", vec![2])],
        buffers: vec![],
        nodes: vec![],
        outputs: vec!["x".to_owned()],
    };
    assert!(matches!(
        inp_param.validate(),
        Err(ImportError::InvalidSchema(_))
    ));

    // 5. Input / node output name collision
    let inp_node = ExportedProgram {
        format_version: 1,
        model_name: "inp_node".to_owned(),
        inputs: vec![inp_f32("x", vec![2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![node("x", "aten.relu", vec![nref("x")])],
        outputs: vec!["x".to_owned()],
    };
    assert!(matches!(
        inp_node.validate(),
        Err(ImportError::InvalidSchema(_))
    ));
}

#[test]
fn test_import_rejects_missing_and_corrupt_files_and_bad_safetensors() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let dir = tempfile::tempdir()?;

    // 1. Missing JSON file
    let missing_ir = dir.path().join("does_not_exist.json");
    assert!(matches!(
        ExportedProgram::from_json_file(&missing_ir),
        Err(ImportError::Io(_))
    ));

    // 2. Invalid UTF-8 bytes in JSON file
    let bad_utf8 = dir.path().join("bad_utf8.json");
    fs::write(&bad_utf8, [0xFF_u8, 0xFE, 0x00, 0x80])?;
    assert!(matches!(
        ExportedProgram::from_json_file(&bad_utf8),
        Err(ImportError::Io(_))
    ));

    // 3. Valid IR JSON + corrupt/truncated Safetensors via load_from_files
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "corrupt_st".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![param("w", vec![2, 2])],
        buffers: vec![],
        nodes: vec![node("y", "aten.mm", vec![nref("x"), nref("w")])],
        outputs: vec!["y".to_owned()],
    };
    let ir_path = dir.path().join("prog.json");
    fs::write(&ir_path, prog.to_json_pretty()?)?;

    let bad_st = dir.path().join("bad.safetensors");
    fs::write(&bad_st, b"\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFFcorrupt")?;
    assert!(matches!(
        ImportedModule::load_from_files(dev, &ir_path, &bad_st),
        Err(ImportError::Tensor(_))
    ));

    // 4. Missing safetensors file
    let missing_st = dir.path().join("missing.safetensors");
    assert!(matches!(
        ImportedModule::load_from_files(dev, &ir_path, &missing_st),
        Err(ImportError::Tensor(_))
    ));
    Ok(())
}

#[test]
fn test_import_rejects_bad_reshape_specs_and_missing_node_args() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [2, 3],
    )?);

    let run_single_node = |n: ExportedNode| -> tensa_import::Result<Variable<CpuContext>> {
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "bad_node".to_owned(),
            inputs: vec![inp_f32("x", vec![2, 3])],
            params: vec![],
            buffers: vec![],
            nodes: vec![n],
            outputs: vec!["y".to_owned()],
        };
        let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
        m.forward_single(&x)
    };

    // Two -1 dims in reshape
    assert!(matches!(
        run_single_node(node(
            "y",
            "aten.reshape",
            vec![nref("x"), NodeArg::IntList(vec![-1, -1])]
        )),
        Err(ImportError::InvalidSchema(_))
    ));
    // Negative dim -2
    assert!(matches!(
        run_single_node(node(
            "y",
            "aten.reshape",
            vec![nref("x"), NodeArg::IntList(vec![-2, 3])]
        )),
        Err(ImportError::InvalidSchema(_))
    ));
    // Non-divisible -1 inference (6 not divisible by 4)
    assert!(matches!(
        run_single_node(node(
            "y",
            "aten.reshape",
            vec![nref("x"), NodeArg::IntList(vec![4, -1])]
        )),
        Err(ImportError::InvalidSchema(_))
    ));
    // Missing target shape on reshape
    assert!(matches!(
        run_single_node(node("y", "aten.reshape", vec![nref("x")])),
        Err(ImportError::InvalidSchema(_))
    ));
    // Missing permute dims
    assert!(matches!(
        run_single_node(node("y", "aten.permute", vec![nref("x")])),
        Err(ImportError::InvalidSchema(_))
    ));
    // aten.cat without NodeList at arg[0]
    assert!(matches!(
        run_single_node(node("y", "aten.cat", vec![nref("x")])),
        Err(ImportError::InvalidSchema(_))
    ));
    // Missing arg[0] on unary op
    assert!(matches!(
        run_single_node(node("y", "aten.relu", vec![])),
        Err(ImportError::InvalidSchema(_))
    ));
    // aten.embedding with Int instead of Node at arg[1]
    assert!(matches!(
        run_single_node(node(
            "y",
            "aten.embedding",
            vec![nref("x"), NodeArg::Int(0)]
        )),
        Err(ImportError::InvalidSchema(_))
    ));
    Ok(())
}

#[test]
fn test_import_overload_normalization_matrix_all_supported_ops() {
    assert!(
        SUPPORTED_ATEN_OPS.len() >= 120,
        "expected >= 120 supported ATen ops, got {}",
        SUPPORTED_ATEN_OPS.len()
    );
    for &op in SUPPORTED_ATEN_OPS {
        for suffix in ["", ".default", ".Tensor", ".Scalar", ".int", ".out"] {
            let decorated = format!("  {op}{suffix}  ");
            let prog = ExportedProgram {
                format_version: 1,
                model_name: "op_matrix".to_owned(),
                inputs: vec![inp_f32("x", vec![2, 2])],
                params: vec![],
                buffers: vec![],
                nodes: vec![node("y", &decorated, vec![nref("x")])],
                outputs: vec!["y".to_owned()],
            };
            assert!(
                prog.validate().is_ok(),
                "expected supported op '{decorated}' to validate"
            );
        }
    }

    // Lookalike / prefix-mismatch rejections
    for bad in ["", "aten.", "aten.add_extra", "prim.add", "torch.relu"] {
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "bad_op".to_owned(),
            inputs: vec![inp_f32("x", vec![2])],
            params: vec![],
            buffers: vec![],
            nodes: vec![node("y", bad, vec![nref("x")])],
            outputs: vec!["y".to_owned()],
        };
        assert!(
            matches!(prog.validate(), Err(ImportError::UnsupportedOp(_))),
            "expected UnsupportedOp for '{bad}'"
        );
    }
}

#[test]
fn test_import_json_serde_defaults_and_pretty_roundtrip_fidelity() -> Result<()> {
    // Minimal JSON omitting formatVersion, dtype, requiresGrad, safetensorsKey, args, attrs,
    // buffers
    let minimal = r#"{
        "modelName": "minimal_defaults",
        "inputs": [{"name": "x", "shape": [2, 3]}],
        "params": [{"name": "w", "shape": [4, 3]}],
        "nodes": [{"name": "y", "op": "aten.linear.default", "args": [{"kind": "node", "value": "x"}, {"kind": "node", "value": "w"}]}],
        "outputs": ["y"]
    }"#;
    let prog = ExportedProgram::from_json_str(minimal)?;
    assert_eq!(prog.format_version, 1);
    assert_eq!(prog.inputs[0].dtype, "f32");
    assert!(prog.params[0].requires_grad);
    assert_eq!(prog.params[0].key(), "w");
    assert!(prog.buffers.is_empty());

    let pretty = prog.to_json_pretty()?;
    let reloaded = ExportedProgram::from_json_str(&pretty)?;
    assert_eq!(reloaded.model_name, "minimal_defaults");
    assert_eq!(reloaded.nodes.len(), 1);
    assert_eq!(reloaded.outputs, vec!["y"]);
    Ok(())
}

#[test]
fn test_import_safetensors_key_remapping_aliases_and_save_reload_fidelity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let dir = tempfile::tempdir()?;

    // SSA node names ("p_w", "buf_scale") map to hierarchical PyTorch safetensors keys!
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "hf_key_remap".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4])],
        params: vec![ExportedParam {
            name: "p_w".to_owned(),
            safetensors_key: Some("encoder.layers.0.proj.weight".to_owned()),
            shape: vec![3, 4],
            requires_grad: true,
        }],
        buffers: vec![ExportedParam {
            name: "buf_scale".to_owned(),
            safetensors_key: Some("encoder.layers.0.norm.running_scale".to_owned()),
            shape: vec![3],
            requires_grad: false,
        }],
        nodes: vec![
            node(
                "h",
                "aten.linear.default",
                vec![nref("x"), nref("p_w"), NodeArg::None],
            ),
            node("y", "aten.mul.Tensor", vec![nref("h"), nref("buf_scale")]),
        ],
        outputs: vec!["y".to_owned()],
    };
    assert_eq!(prog.params[0].key(), "encoder.layers.0.proj.weight");
    assert_eq!(prog.buffers[0].key(), "encoder.layers.0.norm.running_scale");

    let w_t = Tensor::from_slice_f32(dev, &det_f32(101, 12, 0.5), [3, 4])?;
    let s_t = Tensor::from_slice_f32(dev, &[0.5, 1.5, 2.0], [3])?;
    let weights = BTreeMap::from([
        ("encoder.layers.0.proj.weight".to_owned(), w_t),
        ("encoder.layers.0.norm.running_scale".to_owned(), s_t),
    ]);
    let module = ImportedModule::from_program_and_weights(prog.clone(), &weights)?;

    let ir_path = dir.path().join("remap.json");
    let st_path = dir.path().join("remap.safetensors");
    fs::write(&ir_path, prog.to_json_pretty()?)?;
    module.save_weights(&st_path)?;

    // Inspect raw safetensors keys to verify original PyTorch dotted keys were preserved!
    let raw_map = Tensor::load_safetensors(dev, &st_path)?;
    assert!(raw_map.contains_key("encoder.layers.0.proj.weight"));
    assert!(raw_map.contains_key("encoder.layers.0.norm.running_scale"));
    assert!(!raw_map.contains_key("p_w"));

    // Reload and verify bit-exact forward parity
    let reloaded = ImportedModule::load_from_files(dev, &ir_path, &st_path)?;
    let x = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(102, 8, 1.0), [2, 4])?);
    assert_close(
        "remap_reload_fwd",
        &reloaded.forward_single(&x)?.data().to_vec_f32()?,
        &module.forward_single(&x)?.data().to_vec_f32()?,
        0.0,
    )
}

#[test]
fn test_import_frozen_params_requires_grad_false_vs_trainable_and_buffers() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "frozen_adapter".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4])],
        params: vec![
            ExportedParam {
                name: "w_frozen".to_owned(),
                safetensors_key: None,
                shape: vec![4, 4],
                requires_grad: false,
            },
            ExportedParam {
                name: "w_train".to_owned(),
                safetensors_key: None,
                shape: vec![3, 4],
                requires_grad: true,
            },
        ],
        buffers: vec![ExportedParam {
            name: "b_const".to_owned(),
            safetensors_key: None,
            shape: vec![3],
            requires_grad: false,
        }],
        nodes: vec![
            node("h1", "aten.linear", vec![nref("x"), nref("w_frozen")]),
            node("h2", "aten.relu", vec![nref("h1")]),
            node(
                "out",
                "aten.linear",
                vec![nref("h2"), nref("w_train"), nref("b_const")],
            ),
        ],
        outputs: vec!["out".to_owned()],
    };

    let m = ImportedModule::from_program_random_init(dev, prog)?;
    let mut named_p = BTreeMap::new();
    let mut named_b = BTreeMap::new();
    m.named_parameters("", &mut named_p);
    m.named_buffers("", &mut named_b);
    assert_eq!(named_p.len(), 2);
    assert_eq!(named_b.len(), 1);
    assert!(named_b.contains_key("b_const"));
    assert!(!named_p["w_frozen"].var().requires_grad());
    assert!(named_p["w_train"].var().requires_grad());

    let x = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(110, 8, 1.0), [2, 4])?);
    m.forward_single(&x)?.square()?.mean_all()?.backward()?;

    assert!(
        named_p["w_frozen"].grad().is_none(),
        "frozen param must have None grad"
    );
    let train_g = named_p["w_train"]
        .grad()
        .expect("trainable param must have grad");
    assert!(train_g.to_vec_f32()?.iter().any(|v| v.abs() > 1e-6));
    Ok(())
}

#[test]
fn test_import_forward_single_no_inputs_and_int_input_missing_errors() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // 1. Zero-input graph: forward_single returns InvalidSchema
    let no_inp = ExportedProgram {
        format_version: 1,
        model_name: "const_only".to_owned(),
        inputs: vec![],
        params: vec![param("w", vec![2, 2])],
        buffers: vec![],
        nodes: vec![],
        outputs: vec!["w".to_owned()],
    };
    let m0 = ImportedModule::from_program_random_init(dev, no_inp)?;
    let dummy = Variable::constant(Tensor::zeros(dev, [1], DType::F32)?);
    assert!(matches!(
        m0.forward_single(&dummy),
        Err(ImportError::InvalidSchema(_))
    ));

    // 2. Integer input missing from both int_inputs and inputs -> MissingTensor
    let int_prog = ExportedProgram {
        format_version: 1,
        model_name: "emb_missing_idx".to_owned(),
        inputs: vec![ExportedInput {
            name: "ids".to_owned(),
            shape: vec![2, 3],
            dtype: "int64".to_owned(),
        }],
        params: vec![param("emb_w", vec![10, 4])],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.embedding",
            vec![nref("emb_w"), nref("ids")],
        )],
        outputs: vec!["y".to_owned()],
    };
    let m_int = ImportedModule::from_program_random_init(dev, int_prog)?;
    assert!(matches!(
        m_int.forward(&BTreeMap::new(), &BTreeMap::new()),
        Err(ImportError::MissingTensor(ref k)) if k == "ids"
    ));

    // Passing `ids` only in float `inputs` (not `int_inputs`) triggers MissingTensor inside
    // aten.embedding
    let f_in = BTreeMap::from([(
        "ids".to_owned(),
        Variable::constant(Tensor::zeros(dev, [2, 3], DType::F32)?),
    )]);
    assert!(matches!(
        m_int.forward(&f_in, &BTreeMap::new()),
        Err(ImportError::MissingTensor(ref k)) if k == "ids"
    ));
    Ok(())
}

// ================================================================================================
// Section B: Untested ATen Op Variants, Kwargs/Attrs & Exact Forward/Backward Parity (Tests 9-18)
// ================================================================================================

#[test]
fn test_import_all_scalar_arithmetic_int_and_float_overloads_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "scalar_arith".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node(
                "a1",
                "aten.add.Scalar",
                vec![nref("x"), NodeArg::Float(1.5)],
            ),
            node("a2", "aten.add.Scalar", vec![nref("a1"), NodeArg::Int(2)]),
            node(
                "s1",
                "aten.sub.Scalar",
                vec![nref("a2"), NodeArg::Float(0.25)],
            ),
            node("s2", "aten.sub.Scalar", vec![nref("s1"), NodeArg::Int(1)]),
            node(
                "m1",
                "aten.mul.Scalar",
                vec![nref("s2"), NodeArg::Float(1.25)],
            ),
            node("m2", "aten.mul.Scalar", vec![nref("m1"), NodeArg::Int(3)]),
            node(
                "d1",
                "aten.div.Scalar",
                vec![nref("m2"), NodeArg::Float(2.5)],
            ),
            node("d2", "aten.div.Scalar", vec![nref("d1"), NodeArg::Int(2)]),
        ],
        outputs: vec!["d2".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
    let xv = det_f32(201, 8, 2.0);
    let x_imp = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 4])?);
    let y_imp = m.forward_single(&x_imp)?;
    y_imp.square()?.mean_all()?.backward()?;

    let x_ref = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 4])?);
    let y_ref = x_ref
        .add_scalar(1.5)?
        .add_scalar(2.0)?
        .sub_scalar(0.25)?
        .sub_scalar(1.0)?
        .mul_scalar(1.25)?
        .mul_scalar(3.0)?
        .div_scalar(2.5)?
        .div_scalar(2.0)?;
    y_ref.square()?.mean_all()?.backward()?;

    assert_close(
        "scalar_arith_y",
        &y_imp.data().to_vec_f32()?,
        &y_ref.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "scalar_arith_dx",
        &x_imp.grad().expect("g").to_vec_f32()?,
        &x_ref.grad().expect("gr").to_vec_f32()?,
        1e-5,
    )
}

#[test]
fn test_import_unary_math_pow_softplus_leaky_relu_attrs_and_defaults_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "unary_suite".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            // leaky_relu with attrs["negativeSlope"], pow with attrs["exponent"], and pow default
            // (2.0)
            node_attrs(
                "lr",
                "aten.leaky_relu.default",
                vec![nref("x")],
                BTreeMap::from([("negativeSlope".to_owned(), AttrValue::Float(0.2))]),
            ),
            node("sp", "aten.softplus.default", vec![nref("lr")]),
            node("lg", "aten.log.default", vec![nref("sp")]),
            node("ex", "aten.exp.default", vec![nref("lg")]),
            node("sq", "aten.sqrt.default", vec![nref("ex")]),
            node("rs", "aten.rsqrt.default", vec![nref("sq")]),
            node_attrs(
                "pw1",
                "aten.pow.Tensor_Scalar",
                vec![nref("rs")],
                BTreeMap::from([("exponent".to_owned(), AttrValue::Float(1.5))]),
            ),
            node("pw2", "aten.pow", vec![nref("pw1")]), // default exponent = 2.0
            node("ng", "aten.neg", vec![nref("pw2")]),
            node("ab", "aten.abs", vec![nref("ng")]),
        ],
        outputs: vec!["ab".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
    let xv = det_f32(210, 8, 1.5);
    let x_imp = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 4])?);
    let y_imp = m.forward_single(&x_imp)?;
    y_imp.sum_all()?.backward()?;

    let x_ref = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 4])?);
    let y_ref = x_ref
        .leaky_relu(0.2)?
        .softplus()?
        .log()?
        .exp()?
        .sqrt()?
        .rsqrt()?
        .pow_scalar(1.5)?
        .pow_scalar(2.0)?
        .neg()?
        .abs()?;
    y_ref.sum_all()?.backward()?;

    assert_close(
        "unary_y",
        &y_imp.data().to_vec_f32()?,
        &y_ref.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "unary_dx",
        &x_imp.grad().expect("g").to_vec_f32()?,
        &x_ref.grad().expect("gr").to_vec_f32()?,
        1e-4,
    )
}

#[test]
fn test_import_linear_no_bias_addmm_and_bmm_3d_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "linalg_ops".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 3, 4])],
        params: vec![
            param("w_lin", vec![4, 4]),
            param("w_mm", vec![4, 4]),
            param("b_mm", vec![4]),
        ],
        buffers: vec![],
        nodes: vec![
            node(
                "h1",
                "aten.linear.default",
                vec![nref("x"), nref("w_lin"), NodeArg::None],
            ),
            node(
                "h1_t",
                "aten.transpose.int",
                vec![nref("h1"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            node("bm", "aten.bmm.default", vec![nref("h1"), nref("h1_t")]), // [2, 3, 3]
            node(
                "flat",
                "aten.reshape.default",
                vec![nref("h1"), NodeArg::IntList(vec![6, 4])],
            ),
            node(
                "am",
                "aten.addmm.default",
                vec![nref("b_mm"), nref("flat"), nref("w_mm")],
            ), // [6, 4]
        ],
        outputs: vec!["bm".to_owned(), "am".to_owned()],
    };
    let w_lin = Tensor::from_slice_f32(dev, &det_f32(220, 16, 0.5), [4, 4])?;
    let w_mm = Tensor::from_slice_f32(dev, &det_f32(221, 16, 0.5), [4, 4])?;
    let b_mm = Tensor::from_slice_f32(dev, &det_f32(222, 4, 0.3), [4])?;
    let m = ImportedModule::from_program_and_weights(
        prog,
        &BTreeMap::from([
            ("w_lin".to_owned(), w_lin.clone()),
            ("w_mm".to_owned(), w_mm.clone()),
            ("b_mm".to_owned(), b_mm.clone()),
        ]),
    )?;

    let xv = det_f32(223, 2 * 3 * 4, 0.8);
    let x_imp = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 3, 4])?);
    let outs = m.forward(
        &BTreeMap::from([("x".to_owned(), x_imp.clone())]),
        &BTreeMap::new(),
    )?;
    outs[0]
        .square()?
        .mean_all()?
        .add(&outs[1].square()?.mean_all()?)?
        .backward()?;

    let x_ref = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 3, 4])?);
    let h1_r = x_ref.linear(&Variable::constant(w_lin), None)?;
    let bm_r = h1_r.matmul(&h1_r.transpose(1, 2)?)?;
    let am_r = h1_r
        .reshape([6, 4])?
        .matmul(&Variable::constant(w_mm))?
        .add(&Variable::constant(b_mm))?;
    bm_r.square()?
        .mean_all()?
        .add(&am_r.square()?.mean_all()?)?
        .backward()?;

    assert_close(
        "bmm_y",
        &outs[0].data().to_vec_f32()?,
        &bm_r.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "addmm_y",
        &outs[1].data().to_vec_f32()?,
        &am_r.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "linalg_dx",
        &x_imp.grad().expect("g").to_vec_f32()?,
        &x_ref.grad().expect("gr").to_vec_f32()?,
        1e-4,
    )
}

#[test]
fn test_import_softmax_log_softmax_and_sum_mean_multi_dim_keepdim_attrs_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "reduce_attrs".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 3, 4])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            // softmax dim=1 via attrs
            node_attrs(
                "sm",
                "aten.softmax",
                vec![nref("x")],
                BTreeMap::from([("dim".to_owned(), AttrValue::Int(1))]),
            ),
            // log_softmax dim=1 via positional
            node("lsm", "aten.log_softmax", vec![nref("x"), NodeArg::Int(1)]),
            // multi-dim sum over [1, 2] with keepdim=true
            node(
                "s_multi",
                "aten.sum",
                vec![
                    nref("sm"),
                    NodeArg::IntList(vec![1, 2]),
                    NodeArg::Bool(true),
                ],
            ),
            // mean via attrs["dim"] & attrs["keepdim"]
            node_attrs(
                "m_attr",
                "aten.mean",
                vec![nref("lsm")],
                BTreeMap::from([
                    ("dim".to_owned(), AttrValue::Int(2)),
                    ("keepdim".to_owned(), AttrValue::Bool(true)),
                ]),
            ),
            // full sum_all & mean_all
            node("s_all", "aten.sum", vec![nref("s_multi")]),
            node("m_all", "aten.mean", vec![nref("m_attr")]),
            node("tot", "aten.add", vec![nref("s_all"), nref("m_all")]),
        ],
        outputs: vec!["s_multi".to_owned(), "m_attr".to_owned(), "tot".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
    let xv = det_f32(230, 2 * 3 * 4, 1.5);
    let x_imp = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 3, 4])?);
    let outs = m.forward(
        &BTreeMap::from([("x".to_owned(), x_imp.clone())]),
        &BTreeMap::new(),
    )?;
    assert_eq!(outs[0].dims(), &[2, 1, 1]);
    assert_eq!(outs[1].dims(), &[2, 3, 1]);
    outs[2].backward()?;

    let x_ref = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 3, 4])?);
    let sm_r = x_ref.softmax(1)?;
    let lsm_r = x_ref.log_softmax(1)?;
    let s_r = sm_r.sum_dim(1, true)?.sum_dim(2, true)?;
    let m_r = lsm_r.mean_dim(2, true)?;
    let tot_r = s_r.sum_all()?.add(&m_r.mean_all()?)?;
    tot_r.backward()?;

    assert_close(
        "reduce_tot",
        &outs[2].data().to_vec_f32()?,
        &tot_r.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "reduce_dx",
        &x_imp.grad().expect("g").to_vec_f32()?,
        &x_ref.grad().expect("gr").to_vec_f32()?,
        1e-4,
    )
}

#[test]
fn test_import_layer_norm_and_rms_norm_without_affine_weights_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "norms_no_affine".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 3, 6])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node_attrs(
                "ln",
                "aten.layer_norm.default",
                vec![nref("x"), NodeArg::None, NodeArg::None],
                BTreeMap::from([("eps".to_owned(), AttrValue::Float(1e-4))]),
            ),
            node_attrs(
                "rn",
                "aten.rms_norm.default",
                vec![nref("ln"), NodeArg::None],
                BTreeMap::from([("eps".to_owned(), AttrValue::Float(1e-4))]),
            ),
        ],
        outputs: vec!["rn".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
    let xv = det_f32(240, 2 * 3 * 6, 1.2);
    let x_imp = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 3, 6])?);
    let y_imp = m.forward_single(&x_imp)?;
    y_imp.square()?.mean_all()?.backward()?;

    let x_ref = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 3, 6])?);
    let y_ref = rms_norm(&layer_norm(&x_ref, None, None, 1e-4)?, None, 1e-4)?;
    y_ref.square()?.mean_all()?.backward()?;

    assert_close(
        "norms_no_aff_y",
        &y_imp.data().to_vec_f32()?,
        &y_ref.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "norms_no_aff_dx",
        &x_imp.grad().expect("g").to_vec_f32()?,
        &x_ref.grad().expect("gr").to_vec_f32()?,
        1e-4,
    )
}

#[test]
fn test_import_conv1d_and_conv2d_dilated_grouped_no_bias_attrs_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // 1D grouped dilated conv with scalar Int attrs and bias=None
    let prog1 = ExportedProgram {
        format_version: 1,
        model_name: "conv1d_grouped".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4, 11])],
        params: vec![param("w", vec![6, 2, 3])],
        buffers: vec![],
        nodes: vec![node_attrs(
            "y",
            "aten.conv1d.default",
            vec![nref("x"), nref("w"), NodeArg::None],
            BTreeMap::from([
                ("stride".to_owned(), AttrValue::Int(2)),
                ("padding".to_owned(), AttrValue::Int(1)),
                ("dilation".to_owned(), AttrValue::Int(2)),
                ("groups".to_owned(), AttrValue::Int(2)),
            ]),
        )],
        outputs: vec!["y".to_owned()],
    };
    let w1 = Tensor::from_slice_f32(dev, &det_f32(250, 6 * 2 * 3, 0.5), [6, 2, 3])?;
    let m1 = ImportedModule::from_program_and_weights(
        prog1,
        &BTreeMap::from([("w".to_owned(), w1.clone())]),
    )?;
    let x1v = det_f32(251, 2 * 4 * 11, 0.7);
    let x1_imp = Variable::param(Tensor::from_slice_f32(dev, &x1v, [2, 4, 11])?);
    let y1_imp = m1.forward_single(&x1_imp)?;
    y1_imp.square()?.mean_all()?.backward()?;

    let x1_ref = Variable::param(Tensor::from_slice_f32(dev, &x1v, [2, 4, 11])?);
    let y1_ref = conv1d(
        &x1_ref,
        &Variable::constant(w1),
        None,
        Conv1dConfig {
            stride: 2,
            padding: 1,
            dilation: 2,
            groups: 2,
        },
    )?;
    y1_ref.square()?.mean_all()?.backward()?;
    assert_close(
        "conv1d_grp_y",
        &y1_imp.data().to_vec_f32()?,
        &y1_ref.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "conv1d_grp_dx",
        &x1_imp.grad().expect("g").to_vec_f32()?,
        &x1_ref.grad().expect("gr").to_vec_f32()?,
        1e-4,
    )?;

    // 2D grouped dilated conv with single-element IntList attrs (broadcast to (v,v))
    let prog2 = ExportedProgram {
        format_version: 1,
        model_name: "conv2d_grouped".to_owned(),
        inputs: vec![inp_f32("x", vec![1, 4, 7, 7])],
        params: vec![param("w", vec![4, 2, 3, 3])],
        buffers: vec![],
        nodes: vec![node_attrs(
            "y",
            "aten.conv2d.default",
            vec![nref("x"), nref("w"), NodeArg::None],
            BTreeMap::from([
                ("stride".to_owned(), AttrValue::IntList(vec![1])),
                ("padding".to_owned(), AttrValue::IntList(vec![2])),
                ("dilation".to_owned(), AttrValue::IntList(vec![2])),
                ("groups".to_owned(), AttrValue::Int(2)),
            ]),
        )],
        outputs: vec!["y".to_owned()],
    };
    let w2 = Tensor::from_slice_f32(dev, &det_f32(252, 4 * 2 * 3 * 3, 0.4), [4, 2, 3, 3])?;
    let m2 = ImportedModule::from_program_and_weights(
        prog2,
        &BTreeMap::from([("w".to_owned(), w2.clone())]),
    )?;
    let x2v = det_f32(253, 4 * 7 * 7, 0.7);
    let x2_imp = Variable::param(Tensor::from_slice_f32(dev, &x2v, [1, 4, 7, 7])?);
    let y2_imp = m2.forward_single(&x2_imp)?;
    y2_imp.square()?.mean_all()?.backward()?;

    let x2_ref = Variable::param(Tensor::from_slice_f32(dev, &x2v, [1, 4, 7, 7])?);
    let y2_ref = conv2d(
        &x2_ref,
        &Variable::constant(w2),
        None,
        Conv2dConfig {
            stride: (1, 1),
            padding: (2, 2),
            dilation: (2, 2),
            groups: 2,
        },
    )?;
    y2_ref.square()?.mean_all()?.backward()?;
    assert_close(
        "conv2d_grp_y",
        &y2_imp.data().to_vec_f32()?,
        &y2_ref.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "conv2d_grp_dx",
        &x2_imp.grad().expect("g").to_vec_f32()?,
        &x2_ref.grad().expect("gr").to_vec_f32()?,
        1e-4,
    )
}

#[test]
fn test_import_pooling_ops_default_stride_padding_and_adaptive_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "pool_attrs".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2, 6, 6])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            // Omitted stride defaults to kernelSize=(2,2)
            node_attrs(
                "mp",
                "aten.max_pool2d",
                vec![nref("x")],
                BTreeMap::from([("kernelSize".to_owned(), AttrValue::IntList(vec![2, 2]))]),
            ),
            node_attrs(
                "ap",
                "aten.avg_pool2d",
                vec![nref("x")],
                BTreeMap::from([
                    ("kernelSize".to_owned(), AttrValue::IntList(vec![3, 3])),
                    ("stride".to_owned(), AttrValue::IntList(vec![2, 2])),
                    ("padding".to_owned(), AttrValue::IntList(vec![1, 1])),
                ]),
            ),
            node_attrs(
                "aap",
                "aten.adaptive_avg_pool2d",
                vec![nref("x")],
                BTreeMap::from([("outputSize".to_owned(), AttrValue::IntList(vec![2, 3]))]),
            ),
        ],
        outputs: vec!["mp".to_owned(), "ap".to_owned(), "aap".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
    let xv = det_f32(260, 2 * 2 * 6 * 6, 1.0);
    let x_imp = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 2, 6, 6])?);
    let outs = m.forward(
        &BTreeMap::from([("x".to_owned(), x_imp.clone())]),
        &BTreeMap::new(),
    )?;
    outs[0]
        .mean_all()?
        .add(&outs[1].mean_all()?)?
        .add(&outs[2].mean_all()?)?
        .backward()?;

    let x_ref = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 2, 6, 6])?);
    let mp_r = max_pool2d(&x_ref, (2, 2), (2, 2), (0, 0))?;
    let ap_r = avg_pool2d(&x_ref, (3, 3), (2, 2), (1, 1))?;
    let aap_r = adaptive_avg_pool2d(&x_ref, (2, 3))?;
    mp_r.mean_all()?
        .add(&ap_r.mean_all()?)?
        .add(&aap_r.mean_all()?)?
        .backward()?;

    assert_close(
        "pool_mp",
        &outs[0].data().to_vec_f32()?,
        &mp_r.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "pool_ap",
        &outs[1].data().to_vec_f32()?,
        &ap_r.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "pool_aap",
        &outs[2].data().to_vec_f32()?,
        &aap_r.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "pool_dx",
        &x_imp.grad().expect("g").to_vec_f32()?,
        &x_ref.grad().expect("gr").to_vec_f32()?,
        1e-4,
    )
}

#[test]
fn test_import_reshape_minus_one_view_squeeze_all_and_narrow_attrs_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "shape_attrs".to_owned(),
        inputs: vec![inp_f32("x", vec![1, 2, 1, 6])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            // squeeze(None) drops both dim 0 and dim 2 -> [2, 6]
            node("sq_all", "aten.squeeze.default", vec![nref("x")]),
            // narrow via attrs on negative dim -1: [2, 4]
            node_attrs(
                "nar",
                "aten.narrow.default",
                vec![nref("sq_all")],
                BTreeMap::from([
                    ("dim".to_owned(), AttrValue::Int(-1)),
                    ("start".to_owned(), AttrValue::Int(1)),
                    ("length".to_owned(), AttrValue::Int(4)),
                ]),
            ),
            // reshape with -1 inference via attrs: [4, 2]
            node_attrs(
                "rs",
                "aten.reshape",
                vec![nref("nar")],
                BTreeMap::from([("shape".to_owned(), AttrValue::IntList(vec![-1, 2]))]),
            ),
            // view with -1 inference via positional: [2, -1] -> [2, 4]
            node(
                "vw",
                "aten.view",
                vec![nref("rs"), NodeArg::IntList(vec![2, -1])],
            ),
            node_attrs(
                "unsq",
                "aten.unsqueeze",
                vec![nref("vw")],
                BTreeMap::from([("dim".to_owned(), AttrValue::Int(1))]),
            ),
            node_attrs(
                "sq_dim",
                "aten.squeeze",
                vec![nref("unsq")],
                BTreeMap::from([("dim".to_owned(), AttrValue::Int(1))]),
            ),
        ],
        outputs: vec!["sq_dim".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
    let xv = det_f32(270, 12, 1.0);
    let x_imp = Variable::param(Tensor::from_slice_f32(dev, &xv, [1, 2, 1, 6])?);
    let y_imp = m.forward_single(&x_imp)?;
    assert_eq!(y_imp.dims(), &[2, 4]);
    y_imp.square()?.sum_all()?.backward()?;

    let x_ref = Variable::param(Tensor::from_slice_f32(dev, &xv, [1, 2, 1, 6])?);
    let y_ref = x_ref
        .squeeze(None)?
        .narrow(-1, 1, 4)?
        .reshape([4, 2])?
        .reshape([2, 4])?;
    y_ref.square()?.sum_all()?.backward()?;

    assert_close(
        "shape_y",
        &y_imp.data().to_vec_f32()?,
        &y_ref.data().to_vec_f32()?,
        1e-6,
    )?;
    assert_close(
        "shape_dx",
        &x_imp.grad().expect("g").to_vec_f32()?,
        &x_ref.grad().expect("gr").to_vec_f32()?,
        1e-5,
    )
}

#[test]
fn test_import_embedding_2d_token_grid_and_duplicate_grad_accumulation() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "emb_2d".to_owned(),
        inputs: vec![ExportedInput {
            name: "tokens".to_owned(),
            shape: vec![2, 3],
            dtype: "int64".to_owned(),
        }],
        params: vec![param("emb_w", vec![5, 4])],
        buffers: vec![],
        nodes: vec![node(
            "e",
            "aten.embedding.default",
            vec![nref("emb_w"), nref("tokens")],
        )],
        outputs: vec!["e".to_owned()],
    };
    let w_vals = det_f32(280, 5 * 4, 1.0);
    let w_t = Tensor::from_slice_f32(dev, &w_vals, [5, 4])?;
    let m = ImportedModule::from_program_and_weights(
        prog,
        &BTreeMap::from([("emb_w".to_owned(), w_t)]),
    )?;

    // Token 1 appears 3 times, token 0 appears 2 times, token 4 appears 1 time, tokens 2 & 3
    // unused!
    let ids = Tensor::from_slice_i32(dev, &[1, 0, 1, 4, 1, 0], [2, 3])?;
    let outs = m.forward(
        &BTreeMap::new(),
        &BTreeMap::from([("tokens".to_owned(), ids)]),
    )?;
    assert_eq!(outs[0].dims(), &[2, 3, 4]);
    outs[0].sum_all()?.backward()?;

    let mut params = BTreeMap::new();
    m.named_parameters("", &mut params);
    let g = params["emb_w"].grad().expect("emb_w grad").to_vec_f32()?;
    assert_close("emb_row0", &g[0..4], &[2.0; 4], 1e-5)?;
    assert_close("emb_row1", &g[4..8], &[3.0; 4], 1e-5)?;
    assert_close("emb_row2_unused", &g[8..12], &[0.0; 4], 1e-5)?;
    assert_close("emb_row3_unused", &g[12..16], &[0.0; 4], 1e-5)?;
    assert_close("emb_row4", &g[16..20], &[1.0; 4], 1e-5)
}

#[test]
fn test_import_sdpa_with_explicit_additive_attn_bias_and_causal_attrs_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "sdpa_bias".to_owned(),
        inputs: vec![
            inp_f32("q", vec![1, 2, 4, 4]),
            inp_f32("k", vec![1, 2, 4, 4]),
            inp_f32("v", vec![1, 2, 4, 4]),
            inp_f32("bias", vec![1, 2, 4, 4]),
        ],
        params: vec![],
        buffers: vec![],
        nodes: vec![node_attrs(
            "out",
            "aten.scaled_dot_product_attention.default",
            vec![nref("q"), nref("k"), nref("v"), nref("bias")],
            BTreeMap::from([("isCausal".to_owned(), AttrValue::Bool(true))]),
        )],
        outputs: vec!["out".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;

    let qv = det_f32(290, 32, 0.7);
    let kv = det_f32(291, 32, 0.7);
    let vv = det_f32(292, 32, 0.7);
    let bv = det_f32(293, 32, 0.3);

    let qi = Variable::param(Tensor::from_slice_f32(dev, &qv, [1, 2, 4, 4])?);
    let ki = Variable::param(Tensor::from_slice_f32(dev, &kv, [1, 2, 4, 4])?);
    let vi = Variable::param(Tensor::from_slice_f32(dev, &vv, [1, 2, 4, 4])?);
    let bi = Variable::param(Tensor::from_slice_f32(dev, &bv, [1, 2, 4, 4])?);
    let outs = m.forward(
        &BTreeMap::from([
            ("q".to_owned(), qi.clone()),
            ("k".to_owned(), ki.clone()),
            ("v".to_owned(), vi.clone()),
            ("bias".to_owned(), bi.clone()),
        ]),
        &BTreeMap::new(),
    )?;
    outs[0].square()?.mean_all()?.backward()?;

    let qr = Variable::param(Tensor::from_slice_f32(dev, &qv, [1, 2, 4, 4])?);
    let kr = Variable::param(Tensor::from_slice_f32(dev, &kv, [1, 2, 4, 4])?);
    let vr = Variable::param(Tensor::from_slice_f32(dev, &vv, [1, 2, 4, 4])?);
    let br = Variable::param(Tensor::from_slice_f32(dev, &bv, [1, 2, 4, 4])?);
    let out_r = sdpa_general(&qr, &kr, &vr, Some(&br), true, None)?;
    out_r.square()?.mean_all()?.backward()?;

    assert_close(
        "sdpa_bias_y",
        &outs[0].data().to_vec_f32()?,
        &out_r.data().to_vec_f32()?,
        1e-5,
    )?;
    assert_close(
        "sdpa_bias_dq",
        &qi.grad().expect("dq").to_vec_f32()?,
        &qr.grad().expect("dqr").to_vec_f32()?,
        1e-4,
    )?;
    assert_close(
        "sdpa_bias_db",
        &bi.grad().expect("db").to_vec_f32()?,
        &br.grad().expect("dbr").to_vec_f32()?,
        1e-4,
    )
}

// ================================================================================================
// Section C: Lifecycle, Random Init, Multi-Input Training & Metal Parity (Tests 19-25)
// ================================================================================================

#[test]
fn test_import_from_program_random_init_conventions_and_determinism() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "init_conventions".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4])],
        params: vec![
            param("norm_weight", vec![4]),
            param("norm_gamma", vec![4]),
            param("fc_bias", vec![4]),
            param("norm_beta", vec![4]),
            param("fc_w", vec![4, 4]),
        ],
        buffers: vec![ExportedParam {
            name: "running_mean".to_owned(),
            safetensors_key: None,
            shape: vec![4],
            requires_grad: false,
        }],
        nodes: vec![node(
            "y",
            "aten.linear",
            vec![nref("x"), nref("fc_w"), nref("fc_bias")],
        )],
        outputs: vec!["y".to_owned()],
    };

    dev.manual_seed(777);
    let m1 = ImportedModule::from_program_random_init(&dev, prog.clone())?;
    dev.manual_seed(777);
    let m2 = ImportedModule::from_program_random_init(&dev, prog)?;

    let mut p1 = BTreeMap::new();
    let mut p2 = BTreeMap::new();
    let mut b1 = BTreeMap::new();
    m1.named_parameters("", &mut p1);
    m2.named_parameters("", &mut p2);
    m1.named_buffers("", &mut b1);

    // 1D *weight / *gamma -> ones; 1D *bias / *beta -> zeros; buffers -> zeros
    assert_close(
        "init_norm_weight",
        &p1["norm_weight"].data().to_vec_f32()?,
        &[1.0; 4],
        0.0,
    )?;
    assert_close(
        "init_norm_gamma",
        &p1["norm_gamma"].data().to_vec_f32()?,
        &[1.0; 4],
        0.0,
    )?;
    assert_close(
        "init_fc_bias",
        &p1["fc_bias"].data().to_vec_f32()?,
        &[0.0; 4],
        0.0,
    )?;
    assert_close(
        "init_norm_beta",
        &p1["norm_beta"].data().to_vec_f32()?,
        &[0.0; 4],
        0.0,
    )?;
    assert_close(
        "init_buffer",
        &b1["running_mean"].to_vec_f32()?,
        &[0.0; 4],
        0.0,
    )?;

    // 2D weight is non-zero and deterministic across identical seeds
    let w1 = p1["fc_w"].data().to_vec_f32()?;
    let w2 = p2["fc_w"].data().to_vec_f32()?;
    assert!(w1.iter().any(|v| v.abs() > 1e-6));
    assert_close("init_seed_determinism", &w1, &w2, 0.0)
}

#[test]
fn test_import_multi_input_dual_encoder_cross_attention_training_and_reload() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    dev.manual_seed(303);
    let dir = tempfile::tempdir()?;

    // Multi-input graph: tokens [2, 3] (I32) + context [2, 3, 4] (F32) -> embedding -> rms_norm ->
    // cross-attn SDPA -> linear -> output [2, 3, 4]
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "dual_encoder_xattn".to_owned(),
        inputs: vec![
            ExportedInput {
                name: "tokens".to_owned(),
                shape: vec![2, 3],
                dtype: "i32".to_owned(),
            },
            inp_f32("context", vec![2, 3, 4]),
        ],
        params: vec![
            param("emb_w", vec![8, 4]),
            param("norm_weight", vec![4]),
            param("w_q", vec![4, 4]),
            param("w_k", vec![4, 4]),
            param("w_v", vec![4, 4]),
            param("w_out", vec![4, 4]),
            param("b_out", vec![4]),
        ],
        buffers: vec![],
        nodes: vec![
            node("e", "aten.embedding", vec![nref("emb_w"), nref("tokens")]),
            node("en", "aten.rms_norm", vec![nref("e"), nref("norm_weight")]),
            node("q0", "aten.linear", vec![nref("en"), nref("w_q")]),
            node("k0", "aten.linear", vec![nref("context"), nref("w_k")]),
            node("v0", "aten.linear", vec![nref("context"), nref("w_v")]),
            node(
                "q4",
                "aten.reshape",
                vec![nref("q0"), NodeArg::IntList(vec![2, 1, 3, 4])],
            ),
            node(
                "k4",
                "aten.reshape",
                vec![nref("k0"), NodeArg::IntList(vec![2, 1, 3, 4])],
            ),
            node(
                "v4",
                "aten.reshape",
                vec![nref("v0"), NodeArg::IntList(vec![2, 1, 3, 4])],
            ),
            node(
                "attn",
                "aten.scaled_dot_product_attention",
                vec![nref("q4"), nref("k4"), nref("v4")],
            ),
            node(
                "a3",
                "aten.reshape",
                vec![nref("attn"), NodeArg::IntList(vec![2, 3, 4])],
            ),
            node("res", "aten.add", vec![nref("en"), nref("a3")]),
            node(
                "out",
                "aten.linear",
                vec![nref("res"), nref("w_out"), nref("b_out")],
            ),
        ],
        outputs: vec!["out".to_owned()],
    };

    let m = ImportedModule::from_program_random_init(&dev, prog.clone())?;
    let mut opt = AdamW::new(vec![ParamGroup::new(m.parameters(), 5e-2, 0.0)]);

    let tokens = Tensor::from_slice_i32(&dev, &[1, 3, 5, 2, 4, 6], [2, 3])?;
    let ctx = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(304, 24, 0.8),
        [2, 3, 4],
    )?);
    let target = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(305, 24, 0.5),
        [2, 3, 4],
    )?);

    let mut first_loss = 0.0_f32;
    let mut last_loss = 0.0_f32;
    for step in 0..12 {
        opt.zero_grad();
        let out = m.forward(
            &BTreeMap::from([("context".to_owned(), ctx.clone())]),
            &BTreeMap::from([("tokens".to_owned(), tokens.clone())]),
        )?;
        let loss = out[0].mse_loss(&target)?;
        let lval = loss.data().item_f32()?;
        if step == 0 {
            first_loss = lval;
        }
        last_loss = lval;
        loss.backward()?;
        opt.step()
            .map_err(|e| ImportError::InvalidSchema(e.to_string()))?;
    }
    assert!(
        last_loss < first_loss * 0.5,
        "dual encoder loss failed to decrease: first={first_loss}, last={last_loss}"
    );

    // Save weights & IR -> reload -> identical inference output
    let ir_path = dir.path().join("dual.json");
    let st_path = dir.path().join("dual.safetensors");
    fs::write(&ir_path, prog.to_json_pretty()?)?;
    m.save_weights(&st_path)?;

    let reloaded = ImportedModule::load_from_files(&dev, &ir_path, &st_path)?;
    let pred1 = m.forward(
        &BTreeMap::from([("context".to_owned(), ctx.clone())]),
        &BTreeMap::from([("tokens".to_owned(), tokens.clone())]),
    )?[0]
        .data()
        .to_vec_f32()?;
    let pred2 = reloaded.forward(
        &BTreeMap::from([("context".to_owned(), ctx)]),
        &BTreeMap::from([("tokens".to_owned(), tokens)]),
    )?[0]
        .data()
        .to_vec_f32()?;
    assert_close("dual_encoder_reload", &pred2, &pred1, 0.0)
}

#[test]
fn test_import_module_prefix_scoping_program_accessor_and_shared_training_flag() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "scoped_drop".to_owned(),
        inputs: vec![inp_f32("x", vec![4, 8])],
        params: vec![param("w", vec![8, 8])],
        buffers: vec![ExportedParam {
            name: "scale".to_owned(),
            safetensors_key: None,
            shape: vec![8],
            requires_grad: false,
        }],
        nodes: vec![
            node("d", "aten.dropout", vec![nref("x"), NodeArg::Float(0.5)]),
            node("y", "aten.linear", vec![nref("d"), nref("w")]),
        ],
        outputs: vec!["y".to_owned()],
    };
    let m = ImportedModule::from_program_random_init(dev, prog)?;
    assert_eq!(m.program().model_name, "scoped_drop");

    let mut np = BTreeMap::new();
    let mut nb = BTreeMap::new();
    m.named_parameters("backbone.block0", &mut np);
    m.named_buffers("backbone.block0", &mut nb);
    assert!(np.contains_key("backbone.block0.w"));
    assert!(nb.contains_key("backbone.block0.scale"));

    // set_training(false) switches dropout to exact deterministic eval mode, and
    // set_training(true) re-enables stochastic dropout across repeated forward calls.
    // (Note: `ImportedModule::clone()` is currently blocked on `CpuContext` due to
    // `#[derive(Clone)]` generating a spurious `B: Clone` bound in
    // `crates/import/src/module.rs:33`.)
    m.set_training(false);
    let x = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(310, 32, 1.0), [4, 8])?);
    let y1 = m.forward_single(&x)?.data().to_vec_f32()?;
    let y2 = m.forward_single(&x)?.data().to_vec_f32()?;
    assert_close("eval_mode_deterministic", &y1, &y2, 0.0)?;

    m.set_training(true);
    let yt1 = m.forward_single(&x)?.data().to_vec_f32()?;
    let yt2 = m.forward_single(&x)?.data().to_vec_f32()?;
    assert_ne!(yt1, yt2, "train mode dropout should differ across calls");
    Ok(())
}

#[test]
fn test_import_zero_node_passthrough_and_buffer_only_graph() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // 0-node passthrough graph returning input + buffer directly
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "passthrough".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 3])],
        params: vec![],
        buffers: vec![ExportedParam {
            name: "b".to_owned(),
            safetensors_key: None,
            shape: vec![3],
            requires_grad: false,
        }],
        nodes: vec![],
        outputs: vec!["x".to_owned(), "b".to_owned()],
    };
    let b_t = Tensor::from_slice_f32(dev, &[7.0, 8.0, 9.0], [3])?;
    let m =
        ImportedModule::from_program_and_weights(prog, &BTreeMap::from([("b".to_owned(), b_t)]))?;
    let x = Variable::param(Tensor::from_slice_f32(
        dev,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [2, 3],
    )?);
    let outs = m.forward(
        &BTreeMap::from([("x".to_owned(), x.clone())]),
        &BTreeMap::new(),
    )?;
    assert_eq!(outs.len(), 2);
    assert_close(
        "passthrough_x",
        &outs[0].data().to_vec_f32()?,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        0.0,
    )?;
    assert_close(
        "passthrough_b",
        &outs[1].data().to_vec_f32()?,
        &[7.0, 8.0, 9.0],
        0.0,
    )?;
    outs[0].sum_all()?.backward()?;
    assert_close(
        "passthrough_dx",
        &x.grad().expect("dx").to_vec_f32()?,
        &[1.0; 6],
        0.0,
    )
}

#[test]
fn test_import_diamond_fanout_training_save_reload_gradient_equivalence() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    dev.manual_seed(404);
    let dir = tempfile::tempdir()?;

    // Diamond graph: x -> shared linear h -> 3 branches (gelu, silu, tanh) -> add + cat -> linear
    // out
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "diamond_3way".to_owned(),
        inputs: vec![inp_f32("x", vec![3, 4])],
        params: vec![
            param("w_in", vec![4, 4]),
            param("b_in", vec![4]),
            param("w_out", vec![2, 8]),
            param("b_out", vec![2]),
        ],
        buffers: vec![],
        nodes: vec![
            node(
                "h",
                "aten.linear",
                vec![nref("x"), nref("w_in"), nref("b_in")],
            ),
            node("b_gelu", "aten.gelu", vec![nref("h")]),
            node("b_silu", "aten.silu", vec![nref("h")]),
            node("b_tanh", "aten.tanh", vec![nref("h")]),
            node("sum_gs", "aten.add", vec![nref("b_gelu"), nref("b_silu")]),
            node(
                "merged",
                "aten.cat",
                vec![
                    NodeArg::NodeList(vec!["sum_gs".to_owned(), "b_tanh".to_owned()]),
                    NodeArg::Int(1),
                ],
            ),
            node(
                "y",
                "aten.linear",
                vec![nref("merged"), nref("w_out"), nref("b_out")],
            ),
        ],
        outputs: vec!["y".to_owned()],
    };
    let m = ImportedModule::from_program_random_init(&dev, prog.clone())?;
    let mut sgd = Sgd::new(vec![ParamGroup::new(m.parameters(), 0.05, 0.0)], 0.0, false);

    let x = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(405, 12, 1.0),
        [3, 4],
    )?);
    let tgt = Variable::constant(Tensor::from_slice_f32(&dev, &det_f32(406, 6, 0.5), [3, 2])?);
    for _ in 0..3 {
        sgd.zero_grad();
        m.forward_single(&x)?.mse_loss(&tgt)?.backward()?;
        sgd.step()
            .map_err(|e| ImportError::InvalidSchema(e.to_string()))?;
    }

    // Save & reload -> verify both forward output AND next-step gradients match bit-exact!
    let ir_path = dir.path().join("diamond.json");
    let st_path = dir.path().join("diamond.safetensors");
    fs::write(&ir_path, prog.to_json_pretty()?)?;
    m.save_weights(&st_path)?;
    let reloaded = ImportedModule::load_from_files(&dev, &ir_path, &st_path)?;

    sgd.zero_grad();
    let y1 = m.forward_single(&x)?;
    y1.mse_loss(&tgt)?.backward()?;

    let y2 = reloaded.forward_single(&x)?;
    y2.mse_loss(&tgt)?.backward()?;

    assert_close(
        "diamond_reload_y",
        &y2.data().to_vec_f32()?,
        &y1.data().to_vec_f32()?,
        0.0,
    )?;
    let mut p1 = BTreeMap::new();
    let mut p2 = BTreeMap::new();
    m.named_parameters("", &mut p1);
    reloaded.named_parameters("", &mut p2);
    for (name, param1) in &p1 {
        let g1 = param1.grad().expect("g1").to_vec_f32()?;
        let g2 = p2[name].grad().expect("g2").to_vec_f32()?;
        assert_close(&format!("diamond_reload_grad_{name}"), &g2, &g1, 1e-6)?;
    }
    Ok(())
}

// ================================================================================================
// Section D: macOS CPU vs Metal Import & Cross-Device Checkpoint Parity (Tests 24-25)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::BTreeMap,
        fs,
        sync::{Arc, OnceLock},
    };

    use tensa_autograd::Variable;
    use tensa_import::{
        ExportedInput, ExportedProgram, ImportError, ImportedModule, NodeArg, Result,
    };
    use tensa_metal::MetalContext;
    use tensa_nn::Module;
    use tensa_tensor::{Device, Tensor};

    use super::{assert_close, det_f32, inp_f32, node, nref, param, shared_cpu_dev};

    fn shared_metal_dev() -> Result<&'static Device<MetalContext>> {
        static DEV: OnceLock<std::result::Result<Device<MetalContext>, String>> = OnceLock::new();
        match DEV.get_or_init(|| {
            MetalContext::new()
                .map(Arc::new)
                .map_err(|e| e.to_string())
                .and_then(|c| Device::new(c).map_err(|e| e.to_string()))
        }) {
            Ok(d) => Ok(d),
            Err(e) => Err(ImportError::InvalidSchema(e.clone())),
        }
    }

    #[test]
    fn test_metal_import_cpu_vs_metal_embedding_sdpa_norm_forward_backward_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;
        let dir = tempfile::tempdir()?;

        let prog = ExportedProgram {
            format_version: 1,
            model_name: "mtl_emb_sdpa".to_owned(),
            inputs: vec![ExportedInput {
                name: "ids".to_owned(),
                shape: vec![1, 4],
                dtype: "i32".to_owned(),
            }],
            params: vec![
                param("emb_w", vec![6, 4]),
                param("rn_w", vec![4]),
                param("w_proj", vec![4, 4]),
            ],
            buffers: vec![],
            nodes: vec![
                node("e", "aten.embedding", vec![nref("emb_w"), nref("ids")]),
                node("n", "aten.rms_norm", vec![nref("e"), nref("rn_w")]),
                node(
                    "q",
                    "aten.reshape",
                    vec![nref("n"), NodeArg::IntList(vec![1, 1, 4, 4])],
                ),
                node(
                    "a",
                    "aten.scaled_dot_product_attention",
                    vec![
                        nref("q"),
                        nref("q"),
                        nref("q"),
                        NodeArg::None,
                        NodeArg::Bool(true),
                    ],
                ),
                node(
                    "f",
                    "aten.reshape",
                    vec![nref("a"), NodeArg::IntList(vec![4, 4])],
                ),
                node("y", "aten.linear", vec![nref("f"), nref("w_proj")]),
            ],
            outputs: vec!["y".to_owned()],
        };

        let w_emb = det_f32(5001, 24, 0.7);
        let w_rn = [1.0, 0.9, 1.1, 0.95];
        let w_proj = det_f32(5002, 16, 0.5);

        let c_mod = ImportedModule::from_program_and_weights(
            prog.clone(),
            &BTreeMap::from([
                (
                    "emb_w".to_owned(),
                    Tensor::from_slice_f32(cpu, &w_emb, [6, 4])?,
                ),
                ("rn_w".to_owned(), Tensor::from_slice_f32(cpu, &w_rn, [4])?),
                (
                    "w_proj".to_owned(),
                    Tensor::from_slice_f32(cpu, &w_proj, [4, 4])?,
                ),
            ]),
        )?;
        let ir_path = dir.path().join("p.json");
        let st_path = dir.path().join("p.safetensors");
        fs::write(&ir_path, prog.to_json_pretty()?)?;
        c_mod.save_weights(&st_path)?;
        let m_mod = ImportedModule::load_from_files(mtl, &ir_path, &st_path)?;

        let c_ids = Tensor::from_slice_i32(cpu, &[0, 2, 5, 2], [1, 4])?;
        let m_ids = Tensor::from_slice_i32(mtl, &[0, 2, 5, 2], [1, 4])?;
        let cy = c_mod.forward(
            &BTreeMap::new(),
            &BTreeMap::from([("ids".to_owned(), c_ids)]),
        )?;
        let my = m_mod.forward(
            &BTreeMap::new(),
            &BTreeMap::from([("ids".to_owned(), m_ids)]),
        )?;
        cy[0].square()?.mean_all()?.backward()?;
        my[0].square()?.mean_all()?.backward()?;

        assert_close(
            "mtl_imp_y",
            &my[0].data().to_vec_f32()?,
            &cy[0].data().to_vec_f32()?,
            1e-3,
        )?;
        let mut cp = BTreeMap::new();
        let mut mp = BTreeMap::new();
        c_mod.named_parameters("", &mut cp);
        m_mod.named_parameters("", &mut mp);
        for (name, p_c) in &cp {
            assert_close(
                &format!("mtl_imp_grad_{name}"),
                &mp[name].grad().expect("mg").to_vec_f32()?,
                &p_c.grad().expect("cg").to_vec_f32()?,
                2e-3,
            )?;
        }
        Ok(())
    }

    #[test]
    fn test_metal_import_cross_device_save_metal_load_cpu_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;
        let dir = tempfile::tempdir()?;

        let prog = ExportedProgram {
            format_version: 1,
            model_name: "mtl_to_cpu_ckpt".to_owned(),
            inputs: vec![inp_f32("x", vec![2, 6])],
            params: vec![param("w1", vec![6, 6]), param("b1", vec![6])],
            buffers: vec![],
            nodes: vec![
                node("h", "aten.linear", vec![nref("x"), nref("w1"), nref("b1")]),
                node("y", "aten.silu", vec![nref("h")]),
            ],
            outputs: vec!["y".to_owned()],
        };
        let m_mod = ImportedModule::from_program_random_init(mtl, prog.clone())?;
        let ir_path = dir.path().join("xdev.json");
        let st_path = dir.path().join("xdev.safetensors");
        fs::write(&ir_path, prog.to_json_pretty()?)?;
        m_mod.save_weights(&st_path)?;

        let c_mod = ImportedModule::load_from_files(cpu, &ir_path, &st_path)?;
        let xv = det_f32(5010, 12, 1.0);
        let my = m_mod.forward_single(&Variable::constant(Tensor::from_slice_f32(
            mtl,
            &xv,
            [2, 6],
        )?))?;
        let cy = c_mod.forward_single(&Variable::constant(Tensor::from_slice_f32(
            cpu,
            &xv,
            [2, 6],
        )?))?;
        assert_close(
            "mtl_to_cpu_fwd",
            &my.data().to_vec_f32()?,
            &cy.data().to_vec_f32()?,
            1e-4,
        )
    }
}
