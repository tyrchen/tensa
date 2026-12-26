//! Strictly orthogonal adversarial PyTorch ATen Core IR security/fuzzing suite and
//! end-to-end training -> AMP dynamic loss scaling -> Safetensors export -> fresh re-import ->
//! forward & backward gradient parity suite for `tensa-import` (Domain D44 of `clade:VP-50`).
//!
//! Zero overlap with `import_and_optim_e2e.rs`, `import_deep_e2e.rs`, or `pytorch_import_e2e.rs`.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::disallowed_methods)]

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{Arc, OnceLock},
};

use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_import::{
    AttrValue, ExportedInput, ExportedNode, ExportedParam, ExportedProgram, ImportError,
    ImportedModule, NodeArg,
};
use tensa_nn::{Module, Parameter};
use tensa_optim::{
    AdamW, CosineAnnealingLr, Ema, LrScheduler, Muon, Optimizer, ParamGroup, Sgd, clip_grad_norm,
    l1_loss, mse_loss,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
type ForwardAndGrads = (Vec<f32>, BTreeMap<String, Vec<f32>>);

// ============================================================================
// Shared Helpers (Device, Deterministic PRNG, IR Builders, Parity Checks)
// ============================================================================

fn cpu_dev() -> &'static Device<CpuContext> {
    static DEV: OnceLock<Device<CpuContext>> = OnceLock::new();
    DEV.get_or_init(|| Device::new(Arc::new(CpuContext::new())).expect("cpu device"))
}

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn assert_allclose(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: length mismatch ({} vs {})",
        got.len(),
        want.len()
    );
    let mut max_diff = 0.0_f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{label}[{i}]: non-finite got={g} want={w}"
        );
        max_diff = max_diff.max((g - w).abs());
    }
    assert!(
        max_diff <= tol,
        "{label}: max_abs_diff={max_diff:.6e} > tol={tol:.6e}"
    );
}

fn nref(name: &str) -> NodeArg {
    NodeArg::Node(name.to_owned())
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
    attrs: Vec<(&str, AttrValue)>,
) -> ExportedNode {
    ExportedNode {
        name: name.to_owned(),
        op: op.to_owned(),
        args,
        attrs: attrs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
    }
}

fn inp_f32(name: &str, shape: Vec<usize>) -> ExportedInput {
    ExportedInput {
        name: name.to_owned(),
        shape,
        dtype: "f32".to_owned(),
    }
}

fn inp_i32(name: &str, shape: Vec<usize>) -> ExportedInput {
    ExportedInput {
        name: name.to_owned(),
        shape,
        dtype: "i32".to_owned(),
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

fn write_bytes(path: &Path, data: &[u8]) {
    fs::write(path, data).expect("write bytes");
}

/// Builds a deterministic weight map for any `ExportedProgram`.
fn deterministic_weights<B: PrimBackend>(
    dev: &Device<B>,
    prog: &ExportedProgram,
    seed_base: u64,
) -> TestResult<BTreeMap<String, Tensor<B>>> {
    let mut map = BTreeMap::new();
    for (i, p) in prog.params.iter().enumerate() {
        let numel: usize = p.shape.iter().product();
        let vals = if p.shape.len() == 1 && (p.name.contains("gamma") || p.name.contains("norm_w"))
        {
            vec![1.0_f32; numel]
        } else if p.shape.len() == 1 && (p.name.contains("bias") || p.name.contains("beta")) {
            det_vec(seed_base + i as u64 * 31, numel, 0.05)
        } else {
            det_vec(seed_base + i as u64 * 97 + 7, numel, 0.25)
        };
        map.insert(
            p.key().to_owned(),
            Tensor::from_slice_f32(dev, &vals, p.shape.clone())?,
        );
    }
    for (i, b) in prog.buffers.iter().enumerate() {
        let numel: usize = b.shape.iter().product();
        let vals = det_vec(seed_base + 10_000 + i as u64 * 19, numel, 0.2);
        map.insert(
            b.key().to_owned(),
            Tensor::from_slice_f32(dev, &vals, b.shape.clone())?,
        );
    }
    Ok(map)
}

/// Reusable 3-layer Residual MLP (`[B, 4] -> [B, 6] -> LayerNorm -> GELU -> [B, 6] + skip -> [B,
/// 3]`).
fn build_residual_mlp_program() -> ExportedProgram {
    ExportedProgram {
        format_version: 1,
        model_name: "res_mlp_d44".to_owned(),
        inputs: vec![inp_f32("x", vec![4, 4])],
        params: vec![
            param("w1", vec![6, 4]),
            param("b1", vec![6]),
            param("ln_gamma", vec![6]),
            param("ln_beta", vec![6]),
            param("w2", vec![6, 6]),
            param("b2", vec![6]),
            param("w3", vec![3, 6]),
            param("b3", vec![3]),
        ],
        buffers: vec![],
        nodes: vec![
            node(
                "h1",
                "aten.linear.default",
                vec![nref("x"), nref("w1"), nref("b1")],
            ),
            node_attrs(
                "ln1",
                "aten.layer_norm.default",
                vec![nref("h1"), nref("ln_gamma"), nref("ln_beta")],
                vec![("eps", AttrValue::Float(1e-5))],
            ),
            node("act1", "aten.gelu.default", vec![nref("ln1")]),
            node(
                "h2",
                "aten.linear.default",
                vec![nref("act1"), nref("w2"), nref("b2")],
            ),
            node("res", "aten.add.Tensor", vec![nref("h1"), nref("h2")]),
            node(
                "out",
                "aten.linear.default",
                vec![nref("res"), nref("w3"), nref("b3")],
            ),
        ],
        outputs: vec!["out".to_owned()],
    }
}

/// Reusable 2D CNN classifier (`[B, 2, 8, 8] -> conv2d -> relu -> avg_pool -> conv2d -> silu ->
/// adaptive_avg_pool -> reshape -> linear`).
fn build_cnn2d_program() -> ExportedProgram {
    ExportedProgram {
        format_version: 1,
        model_name: "cnn2d_d44".to_owned(),
        inputs: vec![inp_f32("img", vec![2, 2, 8, 8])],
        params: vec![
            param("c1_w", vec![4, 2, 3, 3]),
            param("c1_b", vec![4]),
            param("c2_w", vec![6, 4, 3, 3]),
            param("c2_b", vec![6]),
            param("fc_w", vec![3, 6]),
            param("fc_b", vec![3]),
        ],
        buffers: vec![],
        nodes: vec![
            node_attrs(
                "c1",
                "aten.conv2d.default",
                vec![nref("img"), nref("c1_w"), nref("c1_b")],
                vec![
                    ("stride", AttrValue::IntList(vec![1, 1])),
                    ("padding", AttrValue::IntList(vec![1, 1])),
                ],
            ),
            node("r1", "aten.relu", vec![nref("c1")]),
            node_attrs(
                "p1",
                "aten.avg_pool2d",
                vec![nref("r1")],
                vec![
                    ("kernelSize", AttrValue::IntList(vec![2, 2])),
                    ("stride", AttrValue::IntList(vec![2, 2])),
                ],
            ),
            node_attrs(
                "c2",
                "aten.conv2d",
                vec![nref("p1"), nref("c2_w"), nref("c2_b")],
                vec![
                    ("stride", AttrValue::IntList(vec![1, 1])),
                    ("padding", AttrValue::IntList(vec![1, 1])),
                ],
            ),
            node("r2", "aten.silu", vec![nref("c2")]),
            node_attrs(
                "gap",
                "aten.adaptive_avg_pool2d",
                vec![nref("r2")],
                vec![("outputSize", AttrValue::IntList(vec![1, 1]))],
            ),
            node(
                "flat",
                "aten.reshape",
                vec![nref("gap"), NodeArg::IntList(vec![2, 6])],
            ),
            node(
                "logits",
                "aten.linear",
                vec![nref("flat"), nref("fc_w"), nref("fc_b")],
            ),
        ],
        outputs: vec!["logits".to_owned()],
    }
}

/// Reusable Residual 1D Conv audio encoder (`[B, 3, 12] -> conv1d -> gelu -> conv1d + skip ->
/// rms_norm -> mean(dim=-1)`).
fn build_conv1d_residual_program() -> ExportedProgram {
    ExportedProgram {
        format_version: 1,
        model_name: "conv1d_res_d44".to_owned(),
        inputs: vec![inp_f32("wav", vec![2, 3, 12])],
        params: vec![
            param("c1_w", vec![3, 3, 3]),
            param("c1_b", vec![3]),
            param("c2_w", vec![3, 3, 3]),
            param("c2_b", vec![3]),
            param("rms_gamma", vec![3]),
        ],
        buffers: vec![],
        nodes: vec![
            node_attrs(
                "h1",
                "aten.conv1d",
                vec![nref("wav"), nref("c1_w"), nref("c1_b")],
                vec![
                    ("stride", AttrValue::Int(1)),
                    ("padding", AttrValue::Int(1)),
                ],
            ),
            node("a1", "aten.gelu", vec![nref("h1")]),
            node_attrs(
                "h2",
                "aten.conv1d",
                vec![nref("a1"), nref("c2_w"), nref("c2_b")],
                vec![
                    ("stride", AttrValue::Int(1)),
                    ("padding", AttrValue::Int(1)),
                ],
            ),
            node("res", "aten.add", vec![nref("wav"), nref("h2")]),
            // Transpose [B, C, T] -> [B, T, C] for rms_norm along C, then mean over T
            node(
                "res_t",
                "aten.transpose",
                vec![nref("res"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            node_attrs(
                "norm",
                "aten.rms_norm",
                vec![nref("res_t"), nref("rms_gamma")],
                vec![("eps", AttrValue::Float(1e-5))],
            ),
            node(
                "pooled",
                "aten.mean",
                vec![nref("norm"), NodeArg::Int(1), NodeArg::Bool(false)],
            ),
        ],
        outputs: vec!["pooled".to_owned()],
    }
}

/// Mini causal Transformer block (`Embedding -> RMSNorm -> Causal SDPA -> Residual -> RMSNorm ->
/// SwiGLU -> Residual -> LM Head`).
fn build_mini_transformer_program() -> ExportedProgram {
    // B=2, T=4, D=8, H=2, Dh=4, FFN=12, V=16
    ExportedProgram {
        format_version: 1,
        model_name: "mini_transformer_d44".to_owned(),
        inputs: vec![inp_i32("tokens", vec![2, 4])],
        params: vec![
            param("tok_emb", vec![16, 8]),
            param("norm1_gamma", vec![8]),
            param("wq", vec![8, 8]),
            param("wk", vec![8, 8]),
            param("wv", vec![8, 8]),
            param("wo", vec![8, 8]),
            param("norm2_gamma", vec![8]),
            param("w_gate", vec![12, 8]),
            param("w_up", vec![12, 8]),
            param("w_down", vec![8, 12]),
            param("lm_head", vec![6, 8]),
        ],
        buffers: vec![],
        nodes: vec![
            node(
                "emb",
                "aten.embedding",
                vec![nref("tok_emb"), nref("tokens")],
            ),
            node_attrs(
                "n1",
                "aten.rms_norm",
                vec![nref("emb"), nref("norm1_gamma")],
                vec![("eps", AttrValue::Float(1e-5))],
            ),
            node(
                "q_proj",
                "aten.linear",
                vec![nref("n1"), nref("wq"), NodeArg::None],
            ),
            node(
                "k_proj",
                "aten.linear",
                vec![nref("n1"), nref("wk"), NodeArg::None],
            ),
            node(
                "v_proj",
                "aten.linear",
                vec![nref("n1"), nref("wv"), NodeArg::None],
            ),
            node(
                "q4",
                "aten.reshape",
                vec![nref("q_proj"), NodeArg::IntList(vec![2, 4, 2, 4])],
            ),
            node(
                "k4",
                "aten.reshape",
                vec![nref("k_proj"), NodeArg::IntList(vec![2, 4, 2, 4])],
            ),
            node(
                "v4",
                "aten.reshape",
                vec![nref("v_proj"), NodeArg::IntList(vec![2, 4, 2, 4])],
            ),
            node(
                "qh",
                "aten.transpose",
                vec![nref("q4"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            node(
                "kh",
                "aten.transpose",
                vec![nref("k4"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            node(
                "vh",
                "aten.transpose",
                vec![nref("v4"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            node_attrs(
                "attn",
                "aten.scaled_dot_product_attention",
                vec![nref("qh"), nref("kh"), nref("vh"), NodeArg::None],
                vec![("isCausal", AttrValue::Bool(true))],
            ),
            node(
                "attn_t",
                "aten.transpose",
                vec![nref("attn"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            node(
                "attn_flat",
                "aten.reshape",
                vec![nref("attn_t"), NodeArg::IntList(vec![2, 4, 8])],
            ),
            node(
                "attn_out",
                "aten.linear",
                vec![nref("attn_flat"), nref("wo"), NodeArg::None],
            ),
            node("h1", "aten.add", vec![nref("emb"), nref("attn_out")]),
            node_attrs(
                "n2",
                "aten.rms_norm",
                vec![nref("h1"), nref("norm2_gamma")],
                vec![("eps", AttrValue::Float(1e-5))],
            ),
            node(
                "gate",
                "aten.linear",
                vec![nref("n2"), nref("w_gate"), NodeArg::None],
            ),
            node("gate_act", "aten.silu", vec![nref("gate")]),
            node(
                "up",
                "aten.linear",
                vec![nref("n2"), nref("w_up"), NodeArg::None],
            ),
            node("swiglu", "aten.mul", vec![nref("gate_act"), nref("up")]),
            node(
                "ffn_out",
                "aten.linear",
                vec![nref("swiglu"), nref("w_down"), NodeArg::None],
            ),
            node("h2", "aten.add", vec![nref("h1"), nref("ffn_out")]),
            node(
                "logits",
                "aten.linear",
                vec![nref("h2"), nref("lm_head"), NodeArg::None],
            ),
        ],
        outputs: vec!["logits".to_owned()],
    }
}

/// Captures one-step forward output and all named parameter gradients for a single-input module.
fn eval_forward_and_grads_single<B: PrimBackend>(
    module: &ImportedModule<B>,
    x: &Tensor<B>,
    target: &Tensor<B>,
) -> TestResult<ForwardAndGrads> {
    let mut named = BTreeMap::new();
    module.named_parameters("", &mut named);
    for p in named.values() {
        p.zero_grad();
    }
    let y = module.forward_single(&Variable::constant(x.clone()))?;
    let loss = mse_loss(&y, &Variable::constant(target.clone()))?;
    loss.backward()?;

    let out_vec = y.data().to_vec_f32()?;
    let mut grads = BTreeMap::new();
    for (k, p) in named {
        if let Some(g) = p.grad() {
            grads.insert(k, g.to_vec_f32()?);
        }
    }
    Ok((out_vec, grads))
}

/// Exports `module`'s IR + weights, reloads into a brand-new `ImportedModule`, and verifies both
/// forward output parity AND one-step gradient parity across every trainable parameter.
fn verify_export_reimport_parity_single<B: PrimBackend>(
    label: &str,
    dev: &Device<B>,
    module: &ImportedModule<B>,
    x: &Tensor<B>,
    target: &Tensor<B>,
    tol: f32,
) -> TestResult<()> {
    let dir = tempfile::tempdir()?;
    let ir_path = dir.path().join("model.tensa_ir.json");
    let st_path = dir.path().join("model.safetensors");
    write_bytes(&ir_path, module.program().to_json_pretty()?.as_bytes());
    module.save_weights(&st_path)?;

    let (orig_out, orig_grads) = eval_forward_and_grads_single(module, x, target)?;

    let reloaded = ImportedModule::load_from_files(dev, &ir_path, &st_path)?;
    let (new_out, new_grads) = eval_forward_and_grads_single(&reloaded, x, target)?;

    assert_allclose(&format!("{label}.forward"), &new_out, &orig_out, tol);
    assert_eq!(
        orig_grads.len(),
        new_grads.len(),
        "{label}: grad key count mismatch"
    );
    for (k, g_orig) in &orig_grads {
        let g_new = new_grads
            .get(k)
            .ok_or_else(|| format!("{label}: missing grad for '{k}'"))?;
        assert_allclose(&format!("{label}.grad.{k}"), g_new, g_orig, tol);
    }
    Ok(())
}

/// Dynamic AMP GradScaler simulation (mirrors `torch.amp.GradScaler` / `tensa_graph::GradScaler`)
/// directly on `ImportedModule` parameters via `loss.mul_scalar(scale)` + finite check + unscale.
struct SimGradScaler {
    scale: f32,
    backoff: f32,
    growth: f32,
    growth_interval: usize,
    good_steps: usize,
    skipped_steps: usize,
}

impl SimGradScaler {
    const fn new(init_scale: f32, growth_interval: usize) -> Self {
        Self {
            scale: init_scale,
            backoff: 0.5,
            growth: 2.0,
            growth_interval,
            good_steps: 0,
            skipped_steps: 0,
        }
    }

    fn unscale_and_step<B: PrimBackend, O: Optimizer<B>>(
        &mut self,
        params: &[Parameter<B>],
        opt: &mut O,
        max_norm: Option<f32>,
    ) -> TestResult<bool> {
        let inv_scale = 1.0 / self.scale;
        let mut all_finite = true;
        for p in params {
            if let Some(g) = p.grad() {
                let vals = g.to_vec_f32()?;
                if vals.iter().any(|v| !v.is_finite()) {
                    all_finite = false;
                    break;
                }
                let unscaled = g.mul_scalar(inv_scale)?;
                p.var().set_grad(Some(unscaled));
            }
        }
        if !all_finite {
            self.scale = (self.scale * self.backoff).max(1.0);
            self.good_steps = 0;
            self.skipped_steps += 1;
            return Ok(false);
        }
        if let Some(mn) = max_norm {
            clip_grad_norm(params, mn)?;
        }
        opt.step()?;
        self.good_steps += 1;
        if self.good_steps >= self.growth_interval {
            self.scale *= self.growth;
            self.good_steps = 0;
        }
        Ok(true)
    }
}

// ============================================================================
// Section A: Adversarial PyTorch ATen IR Security & Fuzz Matrix (28 CPU tests)
// ============================================================================

#[test]
fn sec_ir_cyclic_dag_self_loop_rejected() {
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "self_loop".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![node("a", "aten.add", vec![nref("x"), nref("a")])],
        outputs: vec!["a".to_owned()],
    };
    assert!(matches!(
        prog.validate(),
        Err(ImportError::InvalidSchema(_))
    ));
}

#[test]
fn sec_ir_cyclic_dag_2_node_cycle_rejected() {
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "cycle2".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("a", "aten.add", vec![nref("x"), nref("b")]),
            node("b", "aten.add", vec![nref("a"), nref("x")]),
        ],
        outputs: vec!["b".to_owned()],
    };
    assert!(matches!(
        prog.validate(),
        Err(ImportError::InvalidSchema(_))
    ));
}

#[test]
fn sec_ir_cyclic_dag_5_node_cycle_rejected() {
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "cycle5".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("n0", "aten.add", vec![nref("x"), nref("n4")]),
            node("n1", "aten.relu", vec![nref("n0")]),
            node("n2", "aten.silu", vec![nref("n1")]),
            node("n3", "aten.gelu", vec![nref("n2")]),
            node("n4", "aten.tanh", vec![nref("n3")]),
        ],
        outputs: vec!["n4".to_owned()],
    };
    assert!(matches!(
        prog.validate(),
        Err(ImportError::InvalidSchema(_))
    ));
}

#[test]
fn sec_ir_cyclic_dag_via_nodelist_cat_rejected() {
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "cat_cycle".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![node(
            "c",
            "aten.cat",
            vec![
                NodeArg::NodeList(vec!["x".to_owned(), "c".to_owned()]),
                NodeArg::Int(0),
            ],
        )],
        outputs: vec!["c".to_owned()],
    };
    assert!(matches!(
        prog.validate(),
        Err(ImportError::InvalidSchema(_))
    ));
}

#[test]
fn sec_ir_dangling_ssa_ref_in_positional_and_optional_arg() {
    // Dangling arg[0]
    let p0 = ExportedProgram {
        format_version: 1,
        model_name: "dang0".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![node("y", "aten.relu", vec![nref("ghost_0")])],
        outputs: vec!["y".to_owned()],
    };
    assert!(matches!(p0.validate(), Err(ImportError::InvalidSchema(_))));

    // Dangling optional bias arg[2] in aten.linear
    let p2 = ExportedProgram {
        format_version: 1,
        model_name: "dang2".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![param("w", vec![2, 2])],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.linear",
            vec![nref("x"), nref("w"), nref("ghost_bias")],
        )],
        outputs: vec!["y".to_owned()],
    };
    assert!(matches!(p2.validate(), Err(ImportError::InvalidSchema(_))));
}

#[test]
fn sec_ir_dangling_ssa_ref_in_nodelist_and_outputs() {
    let p_nl = ExportedProgram {
        format_version: 1,
        model_name: "dang_nl".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.cat",
            vec![NodeArg::NodeList(vec![
                "x".to_owned(),
                "missing_member".to_owned(),
            ])],
        )],
        outputs: vec!["y".to_owned()],
    };
    assert!(matches!(
        p_nl.validate(),
        Err(ImportError::InvalidSchema(_))
    ));

    let p_out = ExportedProgram {
        format_version: 1,
        model_name: "dang_out".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![node("y", "aten.relu", vec![nref("x")])],
        outputs: vec!["y".to_owned(), "missing_out".to_owned()],
    };
    assert!(matches!(
        p_out.validate(),
        Err(ImportError::InvalidSchema(_))
    ));
}

#[test]
fn sec_ir_unused_orphan_valid_nodes_execute_and_orphan_bad_op_rejected() -> TestResult {
    let dev = cpu_dev();
    let valid_orphan = ExportedProgram {
        format_version: 1,
        model_name: "orphan_ok".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 3])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("dead_branch", "aten.sigmoid", vec![nref("x")]),
            node("live", "aten.add", vec![nref("x"), NodeArg::Float(2.0)]),
        ],
        outputs: vec!["live".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(valid_orphan, &BTreeMap::new())?;
    let x = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
    let out = m
        .forward_single(&Variable::constant(x))?
        .data()
        .to_vec_f32()?;
    assert_allclose("orphan_ok", &out, &[3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 1e-6);

    // Unused orphan node with an unknown op must still be rejected at validate()
    let bad_orphan = ExportedProgram {
        format_version: 1,
        model_name: "orphan_bad".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 3])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("dead_evil", "aten.nonexistent_evil", vec![nref("x")]),
            node("live", "aten.relu", vec![nref("x")]),
        ],
        outputs: vec!["live".to_owned()],
    };
    assert!(matches!(
        bad_orphan.validate(),
        Err(ImportError::UnsupportedOp(_))
    ));
    Ok(())
}

#[test]
fn sec_ir_duplicate_node_output_names_and_shadowing_param() {
    let dup_nodes = ExportedProgram {
        format_version: 1,
        model_name: "dup_node".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("h", "aten.relu", vec![nref("x")]),
            node("h", "aten.silu", vec![nref("h")]),
        ],
        outputs: vec!["h".to_owned()],
    };
    assert!(matches!(
        dup_nodes.validate(),
        Err(ImportError::InvalidSchema(_))
    ));

    let shadow_param = ExportedProgram {
        format_version: 1,
        model_name: "shadow_param".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![param("w", vec![2, 2])],
        buffers: vec![],
        nodes: vec![node("w", "aten.relu", vec![nref("x")])],
        outputs: vec!["w".to_owned()],
    };
    assert!(matches!(
        shadow_param.validate(),
        Err(ImportError::InvalidSchema(_))
    ));
}

#[test]
fn sec_ir_200_deep_chain_stress_forward_and_backward() -> TestResult {
    let dev = cpu_dev();
    let mut nodes = Vec::with_capacity(200);
    let mut prev = "x".to_owned();
    for i in 0..200usize {
        let name = format!("n_{i}");
        if i == 0 {
            nodes.push(node(&name, "aten.mul", vec![nref(&prev), nref("scale")]));
        } else if i % 2 == 0 {
            nodes.push(node(
                &name,
                "aten.add",
                vec![nref(&prev), NodeArg::Float(0.01)],
            ));
        } else {
            nodes.push(node(
                &name,
                "aten.mul",
                vec![nref(&prev), NodeArg::Float(0.995)],
            ));
        }
        prev = name;
    }
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "deep_200".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4])],
        params: vec![param("scale", vec![2, 4])],
        buffers: vec![],
        nodes,
        outputs: vec![prev],
    };
    let mut w = BTreeMap::new();
    w.insert("scale".to_owned(), Tensor::ones(dev, [2, 4], DType::F32)?);
    let m = ImportedModule::from_program_and_weights(prog, &w)?;

    let x = Variable::new(Tensor::ones(dev, [2, 4], DType::F32)?, true);
    let out = m.forward_single(&x)?;
    let loss = out.sum_all()?;
    loss.backward()?;

    let out_vals = out.data().to_vec_f32()?;
    assert!(out_vals.iter().all(|v| v.is_finite()));
    let x_grad = x.grad().expect("x grad").to_vec_f32()?;
    assert!(x_grad.iter().all(|&g| g.is_finite() && g > 0.1));
    Ok(())
}

#[test]
fn sec_ir_shape_product_usize_max_overflow_in_reshape_and_weights() -> TestResult {
    let dev = cpu_dev();
    // 1. aten.reshape with [i64::MAX, 2] -> known_prod saturates, reshape returns Err without panic
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "reshape_overflow".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4])],
        params: vec![],
        buffers: vec![],
        nodes: vec![node(
            "r",
            "aten.reshape",
            vec![nref("x"), NodeArg::IntList(vec![i64::MAX, 2])],
        )],
        outputs: vec!["r".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
    let x = Variable::constant(Tensor::ones(dev, [2, 4], DType::F32)?);
    assert!(m.forward_single(&x).is_err());

    // 2. Param shape product overflow [usize::MAX / 2, 4] fails cleanly during allocation/matching
    let prog_big = ExportedProgram {
        format_version: 1,
        model_name: "param_overflow".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![param("w", vec![usize::MAX / 2, 4])],
        buffers: vec![],
        nodes: vec![node("y", "aten.relu", vec![nref("x")])],
        outputs: vec!["y".to_owned()],
    };
    let mut small_w = BTreeMap::new();
    small_w.insert("w".to_owned(), Tensor::ones(dev, [2, 2], DType::F32)?);
    assert!(matches!(
        ImportedModule::from_program_and_weights(prog_big, &small_w),
        Err(ImportError::InvalidSchema(_))
    ));
    Ok(())
}

#[test]
fn sec_ir_negative_and_zero_invalid_dims_in_reshape() -> TestResult {
    let dev = cpu_dev();
    let bad_specs = [
        vec![-2_i64, 4],
        vec![-1, -1],
        vec![0, -1],
        vec![0, 8],
        vec![3, -1], // 8 is not divisible by 3
    ];
    for spec in bad_specs {
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "bad_reshape".to_owned(),
            inputs: vec![inp_f32("x", vec![2, 4])],
            params: vec![],
            buffers: vec![],
            nodes: vec![node(
                "r",
                "aten.reshape",
                vec![nref("x"), NodeArg::IntList(spec.clone())],
            )],
            outputs: vec!["r".to_owned()],
        };
        let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
        let x = Variable::constant(Tensor::ones(dev, [2, 4], DType::F32)?);
        assert!(
            m.forward_single(&x).is_err(),
            "reshape spec {spec:?} must fail cleanly"
        );
    }
    Ok(())
}

#[test]
fn sec_ir_nan_and_inf_in_scalar_args_and_attrs() -> TestResult {
    let dev = cpu_dev();
    // 1. JSON parser must reject non-standard NaN / Infinity tokens
    let bad_json = r#"{"formatVersion":1,"modelName":"m","inputs":[{"name":"x","shape":[2]}],"nodes":[{"name":"y","op":"aten.add","args":[{"kind":"node","value":"x"},{"kind":"float","value":NaN}]}],"outputs":["y"]}"#;
    assert!(matches!(
        ExportedProgram::from_json_str(bad_json),
        Err(ImportError::Json(_))
    ));

    // 2. Program built in memory with f64::NAN / f64::INFINITY scalar args must not panic
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "nan_inf_scalar".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node(
                "a",
                "aten.add",
                vec![nref("x"), NodeArg::Float(f64::INFINITY)],
            ),
            node("b", "aten.mul", vec![nref("x"), NodeArg::Float(f64::NAN)]),
            node_attrs(
                "c",
                "aten.leaky_relu",
                vec![nref("x")],
                vec![("negativeSlope", AttrValue::Float(f64::NEG_INFINITY))],
            ),
        ],
        outputs: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_owned(),
        Variable::constant(Tensor::from_slice_f32(
            dev,
            &[-1.0, 2.0, -3.0, 4.0],
            [2, 2],
        )?),
    );
    let outs = m.forward(&inputs, &BTreeMap::new())?;
    assert!(outs[0].data().to_vec_f32()?.iter().all(|v| v.is_infinite()));
    assert!(outs[1].data().to_vec_f32()?.iter().all(|v| v.is_nan()));
    assert_eq!(outs[2].data().to_vec_f32()?.len(), 4);
    Ok(())
}

#[test]
fn sec_ir_unknown_aten_ops_and_sneaky_lookalikes() {
    let rejected_ops = [
        "aten..add",
        "aten.",
        "",
        "   ",
        "aten.add_evil",
        "torch.linear",
        "prim.add",
        "ATEN.add",
        "aten.Linear",
        "aten.linear\0",
        "aten.eval",
        "aten.exec.default",
    ];
    for op in rejected_ops {
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "sneaky".to_owned(),
            inputs: vec![inp_f32("x", vec![2, 2])],
            params: vec![],
            buffers: vec![],
            nodes: vec![node("y", op, vec![nref("x")])],
            outputs: vec!["y".to_owned()],
        };
        assert!(
            matches!(prog.validate(), Err(ImportError::UnsupportedOp(_))),
            "op '{op}' must be rejected as UnsupportedOp"
        );
    }

    // NOTE (documented behavior in schema.rs::normalize_aten_op):
    // `normalize_aten_op` splits on the first `.` after `aten.`, so multi-suffix names like
    // `aten.linear.default.evil` currently normalize to `aten.linear` rather than rejecting.
    let multi_suffix = ExportedProgram {
        format_version: 1,
        model_name: "multi_suffix".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![param("w", vec![2, 2])],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.linear.default.evil",
            vec![nref("x"), nref("w")],
        )],
        outputs: vec!["y".to_owned()],
    };
    assert!(matches!(
        multi_suffix.validate(),
        Err(ImportError::UnsupportedOp(_))
    ));
}

#[test]
fn sec_ir_missing_required_positional_args_across_ops() -> TestResult {
    let dev = cpu_dev();
    let cases: Vec<(&str, Vec<NodeArg>)> = vec![
        ("aten.add", vec![]),
        ("aten.add", vec![nref("x")]),
        ("aten.sub", vec![nref("x")]),
        ("aten.mul", vec![nref("x")]),
        ("aten.div", vec![nref("x")]),
        ("aten.linear", vec![nref("x")]),
        ("aten.mm", vec![nref("x")]),
        ("aten.addmm", vec![nref("x"), nref("x")]),
        ("aten.conv1d", vec![nref("x")]),
        ("aten.conv2d", vec![nref("x")]),
        (
            "aten.scaled_dot_product_attention",
            vec![nref("x"), nref("x")],
        ),
        ("aten.reshape", vec![nref("x")]),
        ("aten.permute", vec![nref("x")]),
        ("aten.cat", vec![]),
        ("aten.embedding", vec![nref("x")]),
        ("aten.relu", vec![]),
    ];
    let x = Variable::constant(Tensor::ones(dev, [2, 2], DType::F32)?);
    for (op, args) in cases {
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "missing_args".to_owned(),
            inputs: vec![inp_f32("x", vec![2, 2])],
            params: vec![],
            buffers: vec![],
            nodes: vec![node("y", op, args)],
            outputs: vec!["y".to_owned()],
        };
        let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
        assert!(
            m.forward_single(&x).is_err(),
            "{op} with missing positional args must return Err"
        );
    }
    Ok(())
}

#[test]
fn sec_ir_type_mismatch_int_where_tensor_expected_and_vice_versa() -> TestResult {
    let dev = cpu_dev();
    let cases: Vec<(&str, Vec<NodeArg>)> = vec![
        ("aten.relu", vec![NodeArg::Int(42)]),
        ("aten.linear", vec![NodeArg::Float(1.0), nref("x")]),
        ("aten.linear", vec![nref("x"), NodeArg::Int(1)]),
        ("aten.linear", vec![nref("x"), nref("x"), NodeArg::Int(0)]),
        ("aten.reshape", vec![nref("x"), nref("x")]),
        ("aten.permute", vec![nref("x"), nref("x")]),
        ("aten.cat", vec![NodeArg::Float(1.0), NodeArg::Int(0)]),
        ("aten.cat", vec![nref("x"), NodeArg::Int(0)]),
        ("aten.embedding", vec![nref("x"), NodeArg::Int(0)]),
        ("aten.layer_norm", vec![nref("x"), NodeArg::Bool(true)]),
    ];
    let x = Variable::constant(Tensor::ones(dev, [2, 2], DType::F32)?);
    for (op, args) in cases {
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "type_mismatch".to_owned(),
            inputs: vec![inp_f32("x", vec![2, 2])],
            params: vec![],
            buffers: vec![],
            nodes: vec![node("y", op, args)],
            outputs: vec!["y".to_owned()],
        };
        let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
        assert!(
            matches!(m.forward_single(&x), Err(ImportError::InvalidSchema(_))),
            "{op} with mismatched arg type must fail with InvalidSchema"
        );
    }
    Ok(())
}

#[test]
fn sec_ir_deeply_nested_and_malformed_json_ir() {
    let mut deep = String::new();
    for _ in 0..256 {
        deep.push_str("{\"a\":");
    }
    deep.push('1');
    for _ in 0..256 {
        deep.push('}');
    }
    let bad_inputs = [
        deep.as_str(),
        "",
        "   ",
        "null",
        "[]",
        "{}",
        "{\"formatVersion\":1",
        "\u{FEFF}{\"formatVersion\":1,\"modelName\":\"m\",\"outputs\":[\"x\"]}",
        "{\"formatVersion\":1,\"modelName\":\"m\",\"outputs\":[\"x\"]} trailing",
    ];
    for raw in bad_inputs {
        assert!(
            matches!(
                ExportedProgram::from_json_str(raw),
                Err(ImportError::Json(_))
            ),
            "malformed JSON should fail with ImportError::Json: {raw:.40}"
        );
    }
}

#[test]
fn sec_ir_invalid_version_empty_outputs_and_1000_node_wide_fanout() -> TestResult {
    for bad_ver in [0u32, 2, 99, u32::MAX] {
        let p = ExportedProgram {
            format_version: bad_ver,
            model_name: "bad_ver".to_owned(),
            inputs: vec![inp_f32("x", vec![1])],
            params: vec![],
            buffers: vec![],
            nodes: vec![],
            outputs: vec!["x".to_owned()],
        };
        assert!(matches!(p.validate(), Err(ImportError::InvalidSchema(_))));
    }

    let empty_out = ExportedProgram {
        format_version: 1,
        model_name: "no_out".to_owned(),
        inputs: vec![inp_f32("x", vec![1])],
        params: vec![],
        buffers: vec![],
        nodes: vec![],
        outputs: vec![],
    };
    assert!(matches!(
        empty_out.validate(),
        Err(ImportError::InvalidSchema(_))
    ));

    // 1000-node wide fanout JSON parse + validate completes fast without issue
    let nodes: Vec<ExportedNode> = (0..1000usize)
        .map(|i| node(&format!("w_{i}"), "aten.relu", vec![nref("x")]))
        .collect();
    let wide = ExportedProgram {
        format_version: 1,
        model_name: "wide_1000".to_owned(),
        inputs: vec![inp_f32("x", vec![2])],
        params: vec![],
        buffers: vec![],
        nodes,
        outputs: vec!["w_999".to_owned()],
    };
    let json = wide.to_json_pretty()?;
    let parsed = ExportedProgram::from_json_str(&json)?;
    assert_eq!(parsed.nodes.len(), 1000);
    Ok(())
}

#[test]
fn sec_ir_cwe22_path_traversal_and_directory_paths_in_load_from_files() -> TestResult {
    let dev = cpu_dev();
    let dir = tempfile::tempdir()?;
    let valid_ir = dir.path().join("ok.tensa_ir.json");
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "p".to_owned(),
        inputs: vec![inp_f32("x", vec![2])],
        params: vec![param("w", vec![2])],
        buffers: vec![],
        nodes: vec![node("y", "aten.add", vec![nref("x"), nref("w")])],
        outputs: vec!["y".to_owned()],
    };
    write_bytes(&valid_ir, prog.to_json_pretty()?.as_bytes());

    let traversal_ir = dir.path().join("../../nonexistent_secret_ir.json");
    let traversal_st = dir.path().join("../../nonexistent_secret.safetensors");
    assert!(ImportedModule::load_from_files(dev, &traversal_ir, &traversal_st).is_err());
    assert!(ImportedModule::load_from_files(dev, dir.path(), &traversal_st).is_err());
    assert!(ImportedModule::load_from_files(dev, &valid_ir, dir.path()).is_err());

    let nul_path = dir.path().join("bad\0name.json");
    assert!(ImportedModule::load_from_files(dev, &nul_path, &traversal_st).is_err());
    Ok(())
}

#[test]
fn sec_ir_corrupt_and_truncated_safetensors_files() -> TestResult {
    let dev = cpu_dev();
    let dir = tempfile::tempdir()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "st_fuzz".to_owned(),
        inputs: vec![inp_f32("x", vec![2])],
        params: vec![param("w", vec![2])],
        buffers: vec![],
        nodes: vec![node("y", "aten.add", vec![nref("x"), nref("w")])],
        outputs: vec!["y".to_owned()],
    };
    let ir_path = dir.path().join("ir.json");
    write_bytes(&ir_path, prog.to_json_pretty()?.as_bytes());

    // Header length = u64::MAX (attempt OOM)
    let mut huge_hdr = u64::MAX.to_le_bytes().to_vec();
    huge_hdr.extend_from_slice(b"{}");

    // Valid header claiming 8 bytes of data, but 0 bytes of body present
    let hdr_str = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut trunc_body = (hdr_str.len() as u64).to_le_bytes().to_vec();
    trunc_body.extend_from_slice(hdr_str.as_bytes());

    // Corrupt JSON inside header
    let bad_hdr_json = b"{not_json";
    let mut bad_hdr = (bad_hdr_json.len() as u64).to_le_bytes().to_vec();
    bad_hdr.extend_from_slice(bad_hdr_json);

    let payloads: &[(&str, &[u8])] = &[
        ("empty.safetensors", b""),
        ("short4.safetensors", &[1, 2, 3, 4]),
        ("huge_hdr.safetensors", &huge_hdr),
        ("trunc_body.safetensors", &trunc_body),
        ("bad_hdr.safetensors", &bad_hdr),
    ];
    for (name, data) in payloads {
        let st_path = dir.path().join(name);
        write_bytes(&st_path, data);
        assert!(
            ImportedModule::load_from_files(dev, &ir_path, &st_path).is_err(),
            "corrupt safetensors '{name}' must fail closed without OOM/panic"
        );
    }
    Ok(())
}

#[test]
fn sec_ir_safetensors_wrong_dtype_and_wrong_shape() -> TestResult {
    let dev = cpu_dev();
    let dir = tempfile::tempdir()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "shape_dtype".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 3])],
        params: vec![param("w", vec![4, 3])],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.linear",
            vec![nref("x"), nref("w"), NodeArg::None],
        )],
        outputs: vec!["y".to_owned()],
    };
    let ir_path = dir.path().join("ir.json");
    write_bytes(&ir_path, prog.to_json_pretty()?.as_bytes());

    // 1. Wrong shape [3, 4] instead of [4, 3]
    let st_wrong_shape = dir.path().join("wrong_shape.safetensors");
    let t_bad = Tensor::ones(dev, [3, 4], DType::F32)?;
    Tensor::save_safetensors(&st_wrong_shape, &[("w", &t_bad)])?;
    assert!(matches!(
        ImportedModule::load_from_files(dev, &ir_path, &st_wrong_shape),
        Err(ImportError::InvalidSchema(_))
    ));

    // 2. Wrong dtype (I32 tensor saved for F32 linear weight) -> forward fails cleanly
    let st_wrong_dtype = dir.path().join("wrong_dtype.safetensors");
    let t_i32 = Tensor::from_slice_i32(dev, &[1; 12], [4, 3])?;
    Tensor::save_safetensors(&st_wrong_dtype, &[("w", &t_i32)])?;
    match ImportedModule::load_from_files(dev, &ir_path, &st_wrong_dtype) {
        Err(_) => {}
        Ok(m) => {
            let x = Variable::constant(Tensor::ones(dev, [2, 3], DType::F32)?);
            assert!(
                m.forward_single(&x).is_err(),
                "I32 weight fed into F32 linear must fail cleanly"
            );
        }
    }
    Ok(())
}

#[test]
fn sec_ir_safetensors_missing_param_and_missing_buffer() -> TestResult {
    let dev = cpu_dev();
    let dir = tempfile::tempdir()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "missing_pb".to_owned(),
        inputs: vec![inp_f32("x", vec![2])],
        params: vec![param("w", vec![2])],
        buffers: vec![ExportedParam {
            name: "buf".to_owned(),
            safetensors_key: None,
            shape: vec![2],
            requires_grad: false,
        }],
        nodes: vec![
            node("a", "aten.add", vec![nref("x"), nref("w")]),
            node("y", "aten.add", vec![nref("a"), nref("buf")]),
        ],
        outputs: vec!["y".to_owned()],
    };
    let ir_path = dir.path().join("ir.json");
    write_bytes(&ir_path, prog.to_json_pretty()?.as_bytes());

    let t = Tensor::ones(dev, [2], DType::F32)?;
    // Missing buffer
    let st_no_buf = dir.path().join("no_buf.safetensors");
    Tensor::save_safetensors(&st_no_buf, &[("w", &t)])?;
    assert!(matches!(
        ImportedModule::load_from_files(dev, &ir_path, &st_no_buf),
        Err(ImportError::MissingTensor(ref k)) if k == "buf"
    ));

    // Missing param
    let st_no_param = dir.path().join("no_param.safetensors");
    Tensor::save_safetensors(&st_no_param, &[("buf", &t)])?;
    assert!(matches!(
        ImportedModule::load_from_files(dev, &ir_path, &st_no_param),
        Err(ImportError::MissingTensor(ref k)) if k == "w"
    ));
    Ok(())
}

#[test]
fn sec_ir_safetensors_nan_and_inf_weights_no_panic() -> TestResult {
    let dev = cpu_dev();
    let dir = tempfile::tempdir()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "nan_weights".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![param("w", vec![2, 2])],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.linear",
            vec![nref("x"), nref("w"), NodeArg::None],
        )],
        outputs: vec!["y".to_owned()],
    };
    let ir_path = dir.path().join("ir.json");
    let st_path = dir.path().join("nan.safetensors");
    write_bytes(&ir_path, prog.to_json_pretty()?.as_bytes());
    let w_nan = Tensor::from_slice_f32(
        dev,
        &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0],
        [2, 2],
    )?;
    Tensor::save_safetensors(&st_path, &[("w", &w_nan)])?;

    let m = ImportedModule::load_from_files(dev, &ir_path, &st_path)?;
    let x = Variable::constant(Tensor::ones(dev, [2, 2], DType::F32)?);
    let y = m.forward_single(&x)?;
    let loss = y.sum_all()?;
    loss.backward()?;
    assert!(y.data().to_vec_f32()?.iter().any(|v| v.is_nan()));

    let re_export = dir.path().join("reexport.safetensors");
    m.save_weights(&re_export)?;
    assert!(re_export.exists());
    Ok(())
}

#[test]
fn sec_ir_safetensors_extra_unused_tensors_ignored_cleanly() -> TestResult {
    let dev = cpu_dev();
    let dir = tempfile::tempdir()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "extra_st".to_owned(),
        inputs: vec![inp_f32("x", vec![2])],
        params: vec![param("w", vec![2])],
        buffers: vec![],
        nodes: vec![node("y", "aten.add", vec![nref("x"), nref("w")])],
        outputs: vec!["y".to_owned()],
    };
    let ir_path = dir.path().join("ir.json");
    let st_path = dir.path().join("extra.safetensors");
    write_bytes(&ir_path, prog.to_json_pretty()?.as_bytes());

    let w = Tensor::from_slice_f32(dev, &[1.5, -2.5], [2])?;
    let junk = Tensor::ones(dev, [4, 4], DType::F32)?;
    Tensor::save_safetensors(
        &st_path,
        &[("w", &w), ("unused_a", &junk), ("unused_b", &junk)],
    )?;

    let m = ImportedModule::load_from_files(dev, &ir_path, &st_path)?;
    let out_st = dir.path().join("clean.safetensors");
    m.save_weights(&out_st)?;
    let reloaded_map = Tensor::load_safetensors(dev, &out_st)?;
    assert_eq!(reloaded_map.len(), 1);
    assert!(reloaded_map.contains_key("w"));
    Ok(())
}

#[test]
fn sec_ir_embedding_missing_and_oob_token_id_errors() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "emb_err".to_owned(),
        inputs: vec![inp_i32("ids", vec![2, 3])],
        params: vec![param("table", vec![8, 4])],
        buffers: vec![],
        nodes: vec![node(
            "e",
            "aten.embedding",
            vec![nref("table"), nref("ids")],
        )],
        outputs: vec!["e".to_owned()],
    };
    let weights = deterministic_weights(dev, &prog, 11)?;
    let m = ImportedModule::from_program_and_weights(prog, &weights)?;

    // 1. Missing int_inputs -> MissingTensor
    assert!(matches!(
        m.forward(&BTreeMap::new(), &BTreeMap::new()),
        Err(ImportError::MissingTensor(ref n)) if n == "ids"
    ));

    // 2. Non-I32 tensor passed as int_inputs -> rejected with Tensor error
    let mut wrong_dtype_int = BTreeMap::new();
    wrong_dtype_int.insert(
        "ids".to_owned(),
        Tensor::from_slice_f32(dev, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [2, 3])?,
    );
    assert!(matches!(
        m.forward(&BTreeMap::new(), &wrong_dtype_int),
        Err(ImportError::Autograd(_) | ImportError::Tensor(_))
    ));

    // 3. Out-of-range (99 >= vocab 8) and negative (-1) token IDs are bounds-guarded to zero rows
    //    by `prim_index_select_f32` (zero OOB read/panic) while valid rows stay exact.
    let mut oob_int = BTreeMap::new();
    oob_int.insert(
        "ids".to_owned(),
        Tensor::from_slice_i32(dev, &[0, 99, -1, 2, 3, 4], [2, 3])?,
    );
    let out = m.forward(&BTreeMap::new(), &oob_int)?[0]
        .data()
        .to_vec_f32()?;
    assert_eq!(out.len(), 2 * 3 * 4);
    assert_eq!(&out[4..8], &[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(&out[8..12], &[0.0, 0.0, 0.0, 0.0]);
    let table_v = weights["table"].to_vec_f32()?;
    assert_allclose("emb_valid_row0", &out[0..4], &table_v[0..4], 1e-6);
    Ok(())
}

#[test]
fn sec_ir_narrow_permute_transpose_softmax_oob_dims_rejected() -> TestResult {
    let dev = cpu_dev();
    let x = Variable::constant(Tensor::ones(dev, [2, 4], DType::F32)?);
    let cases = vec![
        node(
            "y",
            "aten.narrow",
            vec![nref("x"), NodeArg::Int(1), NodeArg::Int(2), NodeArg::Int(5)],
        ),
        node(
            "y",
            "aten.narrow",
            vec![nref("x"), NodeArg::Int(5), NodeArg::Int(0), NodeArg::Int(1)],
        ),
        node(
            "y",
            "aten.permute",
            vec![nref("x"), NodeArg::IntList(vec![0, 0])],
        ),
        node(
            "y",
            "aten.permute",
            vec![nref("x"), NodeArg::IntList(vec![0, 1, 2])],
        ),
        node(
            "y",
            "aten.transpose",
            vec![nref("x"), NodeArg::Int(0), NodeArg::Int(9)],
        ),
        node("y", "aten.softmax", vec![nref("x"), NodeArg::Int(9)]),
    ];
    for n in cases {
        let op = n.op.clone();
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "oob_dim".to_owned(),
            inputs: vec![inp_f32("x", vec![2, 4])],
            params: vec![],
            buffers: vec![],
            nodes: vec![n],
            outputs: vec!["y".to_owned()],
        };
        let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
        assert!(m.forward_single(&x).is_err(), "{op} OOB dim must fail");
    }
    Ok(())
}

#[test]
fn sec_ir_conv1d_conv2d_pool2d_invalid_geometry_rejected() -> TestResult {
    let dev = cpu_dev();
    // Conv2d with mismatched in_channels (input has 2, weight expects 3)
    let p_conv2d = ExportedProgram {
        format_version: 1,
        model_name: "bad_c2d".to_owned(),
        inputs: vec![inp_f32("x", vec![1, 2, 4, 4])],
        params: vec![param("w", vec![4, 3, 3, 3])],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.conv2d",
            vec![nref("x"), nref("w"), NodeArg::None],
        )],
        outputs: vec!["y".to_owned()],
    };
    let m2 = ImportedModule::from_program_random_init(dev, p_conv2d)?;
    assert!(
        m2.forward_single(&Variable::constant(Tensor::ones(
            dev,
            [1, 2, 4, 4],
            DType::F32
        )?))
        .is_err()
    );

    // Conv1d kernel (5) larger than input length (3) with padding 0
    let p_conv1d = ExportedProgram {
        format_version: 1,
        model_name: "bad_c1d".to_owned(),
        inputs: vec![inp_f32("x", vec![1, 2, 3])],
        params: vec![param("w", vec![4, 2, 5])],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.conv1d",
            vec![nref("x"), nref("w"), NodeArg::None],
        )],
        outputs: vec!["y".to_owned()],
    };
    let m1 = ImportedModule::from_program_random_init(dev, p_conv1d)?;
    assert!(
        m1.forward_single(&Variable::constant(Tensor::ones(
            dev,
            [1, 2, 3],
            DType::F32
        )?))
        .is_err()
    );

    // MaxPool2d kernel (6,6) > input (4,4)
    let p_pool = ExportedProgram {
        format_version: 1,
        model_name: "bad_pool".to_owned(),
        inputs: vec![inp_f32("x", vec![1, 2, 4, 4])],
        params: vec![],
        buffers: vec![],
        nodes: vec![node_attrs(
            "y",
            "aten.max_pool2d",
            vec![nref("x")],
            vec![("kernelSize", AttrValue::IntList(vec![6, 6]))],
        )],
        outputs: vec!["y".to_owned()],
    };
    let mp = ImportedModule::from_program_and_weights(p_pool, &BTreeMap::new())?;
    assert!(
        mp.forward_single(&Variable::constant(Tensor::ones(
            dev,
            [1, 2, 4, 4],
            DType::F32
        )?))
        .is_err()
    );
    Ok(())
}

#[test]
fn sec_ir_sdpa_shape_mismatch_rejected() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "bad_sdpa".to_owned(),
        inputs: vec![
            inp_f32("q", vec![1, 2, 4, 8]),
            inp_f32("k", vec![1, 2, 4, 6]), // head_dim mismatch 8 != 6
            inp_f32("v", vec![1, 2, 4, 8]),
        ],
        params: vec![],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.scaled_dot_product_attention",
            vec![nref("q"), nref("k"), nref("v"), NodeArg::None],
        )],
        outputs: vec!["y".to_owned()],
    };
    let m = ImportedModule::from_program_and_weights(prog, &BTreeMap::new())?;
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "q".to_owned(),
        Variable::constant(Tensor::ones(dev, [1, 2, 4, 8], DType::F32)?),
    );
    inputs.insert(
        "k".to_owned(),
        Variable::constant(Tensor::ones(dev, [1, 2, 4, 6], DType::F32)?),
    );
    inputs.insert(
        "v".to_owned(),
        Variable::constant(Tensor::ones(dev, [1, 2, 4, 8], DType::F32)?),
    );
    assert!(m.forward(&inputs, &BTreeMap::new()).is_err());
    Ok(())
}

#[test]
fn sec_ir_cat_empty_nodelist_and_mismatched_shapes_rejected() -> TestResult {
    let dev = cpu_dev();
    let p_empty = ExportedProgram {
        format_version: 1,
        model_name: "cat_empty".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 2])],
        params: vec![],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.cat",
            vec![NodeArg::NodeList(vec![]), NodeArg::Int(0)],
        )],
        outputs: vec!["y".to_owned()],
    };
    let me = ImportedModule::from_program_and_weights(p_empty, &BTreeMap::new())?;
    assert!(
        me.forward_single(&Variable::constant(Tensor::ones(dev, [2, 2], DType::F32)?))
            .is_err()
    );

    let p_mismatch = ExportedProgram {
        format_version: 1,
        model_name: "cat_mismatch".to_owned(),
        inputs: vec![inp_f32("a", vec![2, 3]), inp_f32("b", vec![2, 5])],
        params: vec![],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.cat",
            vec![
                NodeArg::NodeList(vec!["a".to_owned(), "b".to_owned()]),
                NodeArg::Int(0),
            ],
        )],
        outputs: vec!["y".to_owned()],
    };
    let mm = ImportedModule::from_program_and_weights(p_mismatch, &BTreeMap::new())?;
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "a".to_owned(),
        Variable::constant(Tensor::ones(dev, [2, 3], DType::F32)?),
    );
    inputs.insert(
        "b".to_owned(),
        Variable::constant(Tensor::ones(dev, [2, 5], DType::F32)?),
    );
    assert!(mm.forward(&inputs, &BTreeMap::new()).is_err());
    Ok(())
}

// ============================================================================
// Section B: End-to-End Composition Roundtrips (22 CPU tests)
// ============================================================================

#[test]
fn rt_residual_mlp_adamw_5steps_export_reimport_forward_and_grad_parity() -> TestResult {
    let dev = cpu_dev();
    let prog = build_residual_mlp_program();
    let weights = deterministic_weights(dev, &prog, 1001)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;

    let x = Tensor::from_slice_f32(dev, &det_vec(1002, 16, 1.0), [4, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(1003, 12, 0.5), [4, 3])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.03,
        1e-3,
    ));
    let loss0 = mse_loss(
        &module.forward_single(&Variable::constant(x.clone()))?,
        &Variable::constant(target.clone()),
    )?
    .data()
    .item_f32()?;
    for _ in 0..5 {
        opt.zero_grad();
        let pred = module.forward_single(&Variable::constant(x.clone()))?;
        let loss = mse_loss(&pred, &Variable::constant(target.clone()))?;
        loss.backward()?;
        opt.step()?;
    }
    let loss5 = mse_loss(
        &module.forward_single(&Variable::constant(x.clone()))?,
        &Variable::constant(target.clone()),
    )?
    .data()
    .item_f32()?;
    assert!(loss5 < loss0, "AdamW must reduce loss: {loss0} -> {loss5}");

    verify_export_reimport_parity_single("res_mlp_adamw", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_residual_mlp_muon_5steps_export_reimport_parity() -> TestResult {
    let dev = cpu_dev();
    let prog = build_residual_mlp_program();
    let weights = deterministic_weights(dev, &prog, 2001)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;

    let x = Tensor::from_slice_f32(dev, &det_vec(2002, 16, 1.0), [4, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(2003, 12, 0.5), [4, 3])?;

    let mut opt = Muon::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.04,
        1e-4,
    ));
    let loss0 = mse_loss(
        &module.forward_single(&Variable::constant(x.clone()))?,
        &Variable::constant(target.clone()),
    )?
    .data()
    .item_f32()?;
    for _ in 0..5 {
        opt.zero_grad();
        let pred = module.forward_single(&Variable::constant(x.clone()))?;
        let loss = mse_loss(&pred, &Variable::constant(target.clone()))?;
        loss.backward()?;
        opt.step()?;
    }
    let loss5 = mse_loss(
        &module.forward_single(&Variable::constant(x.clone()))?,
        &Variable::constant(target.clone()),
    )?
    .data()
    .item_f32()?;
    assert!(loss5 < loss0, "Muon must reduce loss: {loss0} -> {loss5}");

    verify_export_reimport_parity_single("res_mlp_muon", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_residual_mlp_sgd_momentum_5steps_export_reimport_parity() -> TestResult {
    let dev = cpu_dev();
    let prog = build_residual_mlp_program();
    let weights = deterministic_weights(dev, &prog, 3001)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;

    let x = Tensor::from_slice_f32(dev, &det_vec(3002, 16, 1.0), [4, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(3003, 12, 0.5), [4, 3])?;

    let mut opt = Sgd::new(
        ParamGroup::split_decay_groups(module.parameters(), 0.05, 1e-4),
        0.8,
        true,
    );
    let loss0 = mse_loss(
        &module.forward_single(&Variable::constant(x.clone()))?,
        &Variable::constant(target.clone()),
    )?
    .data()
    .item_f32()?;
    for _ in 0..5 {
        opt.zero_grad();
        let pred = module.forward_single(&Variable::constant(x.clone()))?;
        let loss = mse_loss(&pred, &Variable::constant(target.clone()))?;
        loss.backward()?;
        opt.step()?;
    }
    let loss5 = mse_loss(
        &module.forward_single(&Variable::constant(x.clone()))?,
        &Variable::constant(target.clone()),
    )?
    .data()
    .item_f32()?;
    assert!(
        loss5 < loss0,
        "SGD+Nesterov must reduce loss: {loss0} -> {loss5}"
    );

    verify_export_reimport_parity_single("res_mlp_sgd", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_cnn2d_pool_classifier_adamw_5steps_export_reimport_parity() -> TestResult {
    let dev = cpu_dev();
    let prog = build_cnn2d_program();
    let weights = deterministic_weights(dev, &prog, 4001)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;

    let x = Tensor::from_slice_f32(dev, &det_vec(4002, 2 * 2 * 8 * 8, 0.8), [2, 2, 8, 8])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(4003, 6, 0.5), [2, 3])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.02,
        1e-3,
    ));
    let loss0 = mse_loss(
        &module.forward_single(&Variable::constant(x.clone()))?,
        &Variable::constant(target.clone()),
    )?
    .data()
    .item_f32()?;
    for _ in 0..5 {
        opt.zero_grad();
        let pred = module.forward_single(&Variable::constant(x.clone()))?;
        let loss = mse_loss(&pred, &Variable::constant(target.clone()))?;
        loss.backward()?;
        opt.step()?;
    }
    let loss5 = mse_loss(
        &module.forward_single(&Variable::constant(x.clone()))?,
        &Variable::constant(target.clone()),
    )?
    .data()
    .item_f32()?;
    assert!(loss5 < loss0, "CNN2d loss must drop: {loss0} -> {loss5}");

    verify_export_reimport_parity_single("cnn2d", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_conv1d_residual_audio_encoder_adamw_5steps_export_reimport_parity() -> TestResult {
    let dev = cpu_dev();
    let prog = build_conv1d_residual_program();
    let weights = deterministic_weights(dev, &prog, 5001)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;

    let x = Tensor::from_slice_f32(dev, &det_vec(5002, 2 * 3 * 12, 0.7), [2, 3, 12])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(5003, 6, 0.5), [2, 3])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.03,
        1e-3,
    ));
    for _ in 0..5 {
        opt.zero_grad();
        let pred = module.forward_single(&Variable::constant(x.clone()))?;
        let loss = mse_loss(&pred, &Variable::constant(target.clone()))?;
        loss.backward()?;
        opt.step()?;
    }

    verify_export_reimport_parity_single("conv1d_res", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_transformer_embedding_sdpa_rmsnorm_swiglu_5steps_export_reimport_parity() -> TestResult {
    let dev = cpu_dev();
    let prog = build_mini_transformer_program();
    let weights = deterministic_weights(dev, &prog, 6001)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;

    let mut int_in = BTreeMap::new();
    int_in.insert(
        "tokens".to_owned(),
        Tensor::from_slice_i32(dev, &[1, 3, 7, 11, 2, 5, 9, 14], [2, 4])?,
    );
    let target = Tensor::from_slice_f32(dev, &det_vec(6002, 2 * 4 * 6, 0.5), [2, 4, 6])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.02,
        1e-3,
    ));
    let loss0 = mse_loss(
        &module.forward(&BTreeMap::new(), &int_in)?[0],
        &Variable::constant(target.clone()),
    )?
    .data()
    .item_f32()?;
    for _ in 0..5 {
        opt.zero_grad();
        let pred = &module.forward(&BTreeMap::new(), &int_in)?[0];
        let loss = mse_loss(pred, &Variable::constant(target.clone()))?;
        loss.backward()?;
        opt.step()?;
    }
    let loss5 = mse_loss(
        &module.forward(&BTreeMap::new(), &int_in)?[0],
        &Variable::constant(target.clone()),
    )?
    .data()
    .item_f32()?;
    assert!(
        loss5 < loss0,
        "Transformer loss must drop: {loss0} -> {loss5}"
    );

    // Export -> Fresh Re-Import -> Forward + Gradient Parity
    let dir = tempfile::tempdir()?;
    let ir_path = dir.path().join("tfm.json");
    let st_path = dir.path().join("tfm.safetensors");
    write_bytes(&ir_path, module.program().to_json_pretty()?.as_bytes());
    module.save_weights(&st_path)?;

    let run_one = |m: &ImportedModule<CpuContext>| -> TestResult<ForwardAndGrads> {
        let mut named = BTreeMap::new();
        m.named_parameters("", &mut named);
        for p in named.values() {
            p.zero_grad();
        }
        let y = &m.forward(&BTreeMap::new(), &int_in)?[0];
        mse_loss(y, &Variable::constant(target.clone()))?.backward()?;
        let out = y.data().to_vec_f32()?;
        let mut grads = BTreeMap::new();
        for (k, p) in named {
            if let Some(g) = p.grad() {
                grads.insert(k, g.to_vec_f32()?);
            }
        }
        Ok((out, grads))
    };

    let (o1, g1) = run_one(&module)?;
    let fresh = ImportedModule::load_from_files(dev, &ir_path, &st_path)?;
    let (o2, g2) = run_one(&fresh)?;
    assert_allclose("tfm.forward", &o2, &o1, 1e-6);
    for (k, v1) in &g1 {
        assert_allclose(&format!("tfm.grad.{k}"), &g2[k], v1, 1e-6);
    }
    Ok(())
}

#[test]
fn rt_amp_grad_scaler_dynamic_loss_scaling_overflow_skip_and_growth() -> TestResult {
    let dev = cpu_dev();
    let prog = build_residual_mlp_program();
    let weights = deterministic_weights(dev, &prog, 7001)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(7002, 16, 0.8), [4, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(7003, 12, 0.4), [4, 3])?;

    let params = module.parameters();
    let mut opt = AdamW::new(ParamGroup::split_decay_groups(params.clone(), 0.02, 1e-3));
    let mut scaler = SimGradScaler::new(1024.0, 2);

    // Step 0: finite -> steps, good_steps=1
    opt.zero_grad();
    let loss = mse_loss(
        &module.forward_single(&Variable::constant(x.clone()))?,
        &Variable::constant(target.clone()),
    )?;
    loss.mul_scalar(scaler.scale)?.backward()?;
    assert!(scaler.unscale_and_step(&params, &mut opt, Some(1.0))?);

    // Step 1: inject synthetic FP16 overflow (Inf) in first param grad -> MUST skip & backoff 512.0
    let w_before = params[0].data().to_vec_f32()?;
    opt.zero_grad();
    let loss = mse_loss(
        &module.forward_single(&Variable::constant(x.clone()))?,
        &Variable::constant(target.clone()),
    )?;
    loss.mul_scalar(scaler.scale)?.backward()?;
    params[0]
        .var()
        .set_grad(Some(Tensor::full(dev, params[0].shape(), f32::INFINITY)?));
    assert!(!scaler.unscale_and_step(&params, &mut opt, Some(1.0))?);
    assert_eq!(scaler.skipped_steps, 1);
    assert!((scaler.scale - 512.0).abs() < 1e-6);
    assert_eq!(params[0].data().to_vec_f32()?, w_before);

    // Steps 2 & 3: 2 consecutive finite steps -> scale grows back to 1024.0
    for _ in 0..2 {
        opt.zero_grad();
        let loss = mse_loss(
            &module.forward_single(&Variable::constant(x.clone()))?,
            &Variable::constant(target.clone()),
        )?;
        loss.mul_scalar(scaler.scale)?.backward()?;
        assert!(scaler.unscale_and_step(&params, &mut opt, Some(1.0))?);
    }
    assert!((scaler.scale - 1024.0).abs() < 1e-6);

    verify_export_reimport_parity_single("amp_scaler", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_amp_grad_scaler_equivalence_to_unscaled_fp32_training() -> TestResult {
    let dev = cpu_dev();
    let prog = build_residual_mlp_program();
    let weights = deterministic_weights(dev, &prog, 7101)?;
    let m_fp32 = ImportedModule::from_program_and_weights(prog.clone(), &weights)?;
    let m_amp = ImportedModule::from_program_and_weights(prog, &weights)?;

    let x = Tensor::from_slice_f32(dev, &det_vec(7102, 16, 0.6), [4, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(7103, 12, 0.3), [4, 3])?;

    let mut opt_fp32 = AdamW::new(ParamGroup::split_decay_groups(
        m_fp32.parameters(),
        0.02,
        1e-3,
    ));
    let p_amp = m_amp.parameters();
    let mut opt_amp = AdamW::new(ParamGroup::split_decay_groups(p_amp.clone(), 0.02, 1e-3));
    let mut scaler = SimGradScaler::new(256.0, 100);

    for _ in 0..5 {
        opt_fp32.zero_grad();
        let l1 = mse_loss(
            &m_fp32.forward_single(&Variable::constant(x.clone()))?,
            &Variable::constant(target.clone()),
        )?;
        l1.backward()?;
        opt_fp32.step()?;

        opt_amp.zero_grad();
        let l2 = mse_loss(
            &m_amp.forward_single(&Variable::constant(x.clone()))?,
            &Variable::constant(target.clone()),
        )?;
        l2.mul_scalar(scaler.scale)?.backward()?;
        assert!(scaler.unscale_and_step(&p_amp, &mut opt_amp, None)?);
    }

    let y_fp32 = m_fp32
        .forward_single(&Variable::constant(x.clone()))?
        .data()
        .to_vec_f32()?;
    let y_amp = m_amp
        .forward_single(&Variable::constant(x))?
        .data()
        .to_vec_f32()?;
    assert_allclose("amp_vs_fp32", &y_amp, &y_fp32, 1e-5);
    Ok(())
}

#[test]
fn rt_imported_module_clone_shared_training_and_params_pr201_lock() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "clone_pr201".to_owned(),
        inputs: vec![inp_f32("x", vec![4, 8])],
        params: vec![param("w", vec![8, 8]), param("b", vec![8])],
        buffers: vec![],
        nodes: vec![
            node("h", "aten.linear", vec![nref("x"), nref("w"), nref("b")]),
            node_attrs(
                "out",
                "aten.dropout",
                vec![nref("h")],
                vec![("p", AttrValue::Float(0.5))],
            ),
        ],
        outputs: vec!["out".to_owned()],
    };
    let weights = deterministic_weights(dev, &prog, 7201)?;
    let orig = ImportedModule::from_program_and_weights(prog, &weights)?;
    let cloned = orig.clone();

    let x = Tensor::from_slice_f32(dev, &det_vec(7202, 32, 1.0), [4, 8])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(7203, 32, 0.5), [4, 8])?;

    // Toggling eval on `cloned` MUST also put `orig` in eval mode (shared Arc<AtomicBool>)
    cloned.set_training(false);
    let o_eval = orig
        .forward_single(&Variable::constant(x.clone()))?
        .data()
        .to_vec_f32()?;
    let c_eval = cloned
        .forward_single(&Variable::constant(x.clone()))?
        .data()
        .to_vec_f32()?;
    assert_allclose("clone_shared_eval", &c_eval, &o_eval, 1e-7);

    // Stepping optimizer on `orig` MUST immediately update `cloned` (shared Parameter handles)
    let mut opt = AdamW::new(ParamGroup::split_decay_groups(orig.parameters(), 0.05, 0.0));
    for _ in 0..3 {
        opt.zero_grad();
        let y = orig.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt.step()?;
    }
    let o_after = orig
        .forward_single(&Variable::constant(x.clone()))?
        .data()
        .to_vec_f32()?;
    let c_after = cloned
        .forward_single(&Variable::constant(x))?
        .data()
        .to_vec_f32()?;
    assert_allclose("clone_shared_weights_after_step", &c_after, &o_after, 1e-7);
    assert_ne!(o_after, o_eval);
    Ok(())
}

#[test]
fn rt_imported_module_eval_vs_train_dropout_determinism_and_reimport() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "drop_eval".to_owned(),
        inputs: vec![inp_f32("x", vec![8, 16])],
        params: vec![param("w", vec![16, 16])],
        buffers: vec![],
        nodes: vec![
            node(
                "h",
                "aten.linear",
                vec![nref("x"), nref("w"), NodeArg::None],
            ),
            node("d", "aten.dropout", vec![nref("h"), NodeArg::Float(0.5)]),
        ],
        outputs: vec!["d".to_owned()],
    };
    let weights = deterministic_weights(dev, &prog, 7301)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(7302, 128, 1.0), [8, 16])?;

    module.set_training(true);
    let y_train = module
        .forward_single(&Variable::constant(x.clone()))?
        .data()
        .to_vec_f32()?;
    let zeros = y_train.iter().filter(|&&v| v == 0.0).count();
    assert!(
        zeros > 10 && zeros < 120,
        "train dropout should zero ~50% (got {zeros}/128)"
    );

    module.set_training(false);
    let y_eval1 = module
        .forward_single(&Variable::constant(x.clone()))?
        .data()
        .to_vec_f32()?;
    let y_eval2 = module
        .forward_single(&Variable::constant(x.clone()))?
        .data()
        .to_vec_f32()?;
    assert_eq!(y_eval1, y_eval2);

    let dir = tempfile::tempdir()?;
    let ir_p = dir.path().join("d.json");
    let st_p = dir.path().join("d.safetensors");
    write_bytes(&ir_p, module.program().to_json_pretty()?.as_bytes());
    module.save_weights(&st_p)?;
    let fresh = ImportedModule::load_from_files(dev, &ir_p, &st_p)?;
    fresh.set_training(false);
    let y_fresh = fresh
        .forward_single(&Variable::constant(x))?
        .data()
        .to_vec_f32()?;
    assert_allclose("dropout_eval_reimport", &y_fresh, &y_eval1, 1e-7);
    Ok(())
}

#[test]
fn rt_ema_shadow_weights_apply_export_reimport_parity() -> TestResult {
    let dev = cpu_dev();
    let prog = build_residual_mlp_program();
    let weights = deterministic_weights(dev, &prog, 7401)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(7402, 16, 1.0), [4, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(7403, 12, 0.5), [4, 3])?;

    let params = module.parameters();
    let mut opt = AdamW::new(ParamGroup::split_decay_groups(params.clone(), 0.04, 1e-3));
    let mut ema = Ema::new(&params, 0.85)?;

    for _ in 0..5 {
        opt.zero_grad();
        let pred = module.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&pred, &Variable::constant(target.clone()))?.backward()?;
        opt.step()?;
        ema.update(&params)?;
    }

    let raw_out = module
        .forward_single(&Variable::constant(x.clone()))?
        .data()
        .to_vec_f32()?;
    ema.copy_to(&params);
    let ema_out = module
        .forward_single(&Variable::constant(x.clone()))?
        .data()
        .to_vec_f32()?;
    assert_ne!(
        raw_out, ema_out,
        "EMA shadow weights must differ from live weights"
    );

    verify_export_reimport_parity_single("ema_applied", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_lr_scheduler_cosine_warmup_5steps_export_reimport_parity() -> TestResult {
    let dev = cpu_dev();
    let prog = build_residual_mlp_program();
    let weights = deterministic_weights(dev, &prog, 7501)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(7502, 16, 1.0), [4, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(7503, 12, 0.5), [4, 3])?;

    let params = module.parameters();
    let mut opt = AdamW::new(ParamGroup::split_decay_groups(params.clone(), 0.05, 1e-3));
    let sched = CosineAnnealingLr {
        base_lr: 0.05,
        min_lr: 0.005,
        warmup_steps: 2,
        total_steps: 5,
    };

    for step in 0..5 {
        opt.set_lr(sched.lr_at(step));
        opt.zero_grad();
        let pred = module.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&pred, &Variable::constant(target.clone()))?.backward()?;
        clip_grad_norm(&params, 2.0)?;
        opt.step()?;
    }

    verify_export_reimport_parity_single("cosine_sched", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_gradient_accumulation_microbatches_matches_full_batch() -> TestResult {
    let dev = cpu_dev();
    let prog = build_residual_mlp_program();
    let weights = deterministic_weights(dev, &prog, 7601)?;
    let m_full = ImportedModule::from_program_and_weights(prog.clone(), &weights)?;
    let m_acc = ImportedModule::from_program_and_weights(prog, &weights)?;

    let x_all = det_vec(7602, 16, 1.0);
    let y_all = det_vec(7603, 12, 0.5);

    // Full batch (size 4)
    let x4 = Variable::constant(Tensor::from_slice_f32(dev, &x_all, [4, 4])?);
    let y4 = Variable::constant(Tensor::from_slice_f32(dev, &y_all, [4, 3])?);
    mse_loss(&m_full.forward_single(&x4)?, &y4)?.backward()?;

    // Two micro-batches of size 2, scaled by 0.5 each (no zero_grad between micro-batches)
    for mb in 0..2usize {
        let xm = Variable::constant(Tensor::from_slice_f32(
            dev,
            &x_all[mb * 8..(mb + 1) * 8],
            [2, 4],
        )?);
        let ym = Variable::constant(Tensor::from_slice_f32(
            dev,
            &y_all[mb * 6..(mb + 1) * 6],
            [2, 3],
        )?);
        mse_loss(&m_acc.forward_single(&xm)?, &ym)?
            .mul_scalar(0.5)?
            .backward()?;
    }

    let mut g_full = BTreeMap::new();
    let mut g_acc = BTreeMap::new();
    m_full.named_parameters("", &mut g_full);
    m_acc.named_parameters("", &mut g_acc);
    for (k, pf) in g_full {
        let gf = pf.grad().unwrap().to_vec_f32()?;
        let ga = g_acc[&k].grad().unwrap().to_vec_f32()?;
        assert_allclose(&format!("grad_accum.{k}"), &ga, &gf, 1e-5);
    }
    Ok(())
}

#[test]
fn rt_frozen_backbone_plus_trainable_head_export_reimport() -> TestResult {
    let dev = cpu_dev();
    let mut prog = build_residual_mlp_program();
    // Freeze first linear layer + layer_norm
    for p in &mut prog.params {
        if p.name == "w1" || p.name == "b1" || p.name == "ln_gamma" || p.name == "ln_beta" {
            p.requires_grad = false;
        }
    }
    let weights = deterministic_weights(dev, &prog, 7701)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(7702, 16, 1.0), [4, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(7703, 12, 0.5), [4, 3])?;

    let mut named0 = BTreeMap::new();
    module.named_parameters("", &mut named0);
    let w1_before = named0["w1"].data().to_vec_f32()?;
    let w3_before = named0["w3"].data().to_vec_f32()?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.04,
        1e-3,
    ));
    for _ in 0..5 {
        opt.zero_grad();
        let y = module.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt.step()?;
    }

    assert_eq!(named0["w1"].data().to_vec_f32()?, w1_before);
    assert!(named0["w1"].grad().is_none());
    assert_ne!(named0["w3"].data().to_vec_f32()?, w3_before);

    verify_export_reimport_parity_single("frozen_backbone", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_buffer_plus_param_state_preservation_across_training_and_reimport() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "buf_preserve".to_owned(),
        inputs: vec![inp_f32("x", vec![4, 4])],
        params: vec![param("w", vec![3, 4]), param("b", vec![3])],
        buffers: vec![
            ExportedParam {
                name: "running_mean".to_owned(),
                safetensors_key: Some("norm.running_mean".to_owned()),
                shape: vec![4],
                requires_grad: false,
            },
            ExportedParam {
                name: "running_inv_std".to_owned(),
                safetensors_key: Some("norm.running_inv_std".to_owned()),
                shape: vec![4],
                requires_grad: false,
            },
        ],
        nodes: vec![
            node(
                "centered",
                "aten.sub",
                vec![nref("x"), nref("running_mean")],
            ),
            node(
                "normed",
                "aten.mul",
                vec![nref("centered"), nref("running_inv_std")],
            ),
            node(
                "out",
                "aten.linear",
                vec![nref("normed"), nref("w"), nref("b")],
            ),
        ],
        outputs: vec!["out".to_owned()],
    };
    let weights = deterministic_weights(dev, &prog, 7801)?;
    let mean_orig = weights["norm.running_mean"].to_vec_f32()?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;

    let x = Tensor::from_slice_f32(dev, &det_vec(7802, 16, 1.0), [4, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(7803, 12, 0.5), [4, 3])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.04,
        1e-3,
    ));
    for _ in 0..5 {
        opt.zero_grad();
        let y = module.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt.step()?;
    }

    let mut bufs = BTreeMap::new();
    module.named_buffers("", &mut bufs);
    assert_eq!(bufs["running_mean"].to_vec_f32()?, mean_orig);

    verify_export_reimport_parity_single("buf_preserve", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_multi_output_dual_head_combined_loss_5steps_export_reimport() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "dual_head".to_owned(),
        inputs: vec![inp_f32("x", vec![4, 4])],
        params: vec![
            param("w_shared", vec![6, 4]),
            param("b_shared", vec![6]),
            param("w_cls", vec![3, 6]),
            param("w_reg", vec![2, 6]),
        ],
        buffers: vec![],
        nodes: vec![
            node(
                "h",
                "aten.linear",
                vec![nref("x"), nref("w_shared"), nref("b_shared")],
            ),
            node("a", "aten.silu", vec![nref("h")]),
            node(
                "cls",
                "aten.linear",
                vec![nref("a"), nref("w_cls"), NodeArg::None],
            ),
            node(
                "reg",
                "aten.linear",
                vec![nref("a"), nref("w_reg"), NodeArg::None],
            ),
        ],
        outputs: vec!["cls".to_owned(), "reg".to_owned()],
    };
    let weights = deterministic_weights(dev, &prog, 7901)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(7902, 16, 1.0), [4, 4])?;
    let t_cls = Tensor::from_slice_f32(dev, &det_vec(7903, 12, 0.5), [4, 3])?;
    let t_reg = Tensor::from_slice_f32(dev, &det_vec(7904, 8, 0.5), [4, 2])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.03,
        1e-3,
    ));
    for _ in 0..5 {
        opt.zero_grad();
        let mut ins = BTreeMap::new();
        ins.insert("x".to_owned(), Variable::constant(x.clone()));
        let outs = module.forward(&ins, &BTreeMap::new())?;
        let l1 = mse_loss(&outs[0], &Variable::constant(t_cls.clone()))?;
        let l2 = l1_loss(&outs[1], &Variable::constant(t_reg.clone()))?.mul_scalar(0.5)?;
        l1.add(&l2)?.backward()?;
        opt.step()?;
    }

    let dir = tempfile::tempdir()?;
    let ir_p = dir.path().join("dual.json");
    let st_p = dir.path().join("dual.safetensors");
    write_bytes(&ir_p, module.program().to_json_pretty()?.as_bytes());
    module.save_weights(&st_p)?;

    let mut ins = BTreeMap::new();
    ins.insert("x".to_owned(), Variable::constant(x));
    let o_orig = module.forward(&ins, &BTreeMap::new())?;
    let fresh = ImportedModule::load_from_files(dev, &ir_p, &st_p)?;
    let o_new = fresh.forward(&ins, &BTreeMap::new())?;
    assert_allclose(
        "dual.cls",
        &o_new[0].data().to_vec_f32()?,
        &o_orig[0].data().to_vec_f32()?,
        1e-6,
    );
    assert_allclose(
        "dual.reg",
        &o_new[1].data().to_vec_f32()?,
        &o_orig[1].data().to_vec_f32()?,
        1e-6,
    );
    Ok(())
}

#[test]
fn rt_safetensors_key_aliasing_roundtrip_preserves_pytorch_keys() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "key_alias".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4])],
        params: vec![
            ExportedParam {
                name: "w0".to_owned(),
                safetensors_key: Some("model.layers.0.linear.weight".to_owned()),
                shape: vec![3, 4],
                requires_grad: true,
            },
            ExportedParam {
                name: "b0".to_owned(),
                safetensors_key: Some("model.layers.0.linear.bias".to_owned()),
                shape: vec![3],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![node(
            "out",
            "aten.linear",
            vec![nref("x"), nref("w0"), nref("b0")],
        )],
        outputs: vec!["out".to_owned()],
    };
    let weights = deterministic_weights(dev, &prog, 8001)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(8002, 8, 1.0), [2, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(8003, 6, 0.5), [2, 3])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.04,
        1e-3,
    ));
    for _ in 0..5 {
        opt.zero_grad();
        let y = module.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt.step()?;
    }

    let dir = tempfile::tempdir()?;
    let st_p = dir.path().join("aliased.safetensors");
    module.save_weights(&st_p)?;
    let raw = Tensor::load_safetensors(dev, &st_p)?;
    assert!(raw.contains_key("model.layers.0.linear.weight"));
    assert!(raw.contains_key("model.layers.0.linear.bias"));
    assert!(!raw.contains_key("w0"));

    verify_export_reimport_parity_single("key_alias", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_json_pretty_serialize_reload_and_retrain_continuation() -> TestResult {
    let dev = cpu_dev();
    let prog = build_residual_mlp_program();
    let weights = deterministic_weights(dev, &prog, 8101)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(8102, 16, 1.0), [4, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(8103, 12, 0.5), [4, 3])?;

    // Uninterrupted 5 steps with stateless SGD (momentum=0, wd=0)
    let m_uninterrupted = ImportedModule::from_program_and_weights(prog.clone(), &weights)?;
    let mut opt_full = Sgd::new(
        vec![ParamGroup::new(m_uninterrupted.parameters(), 0.05, 0.0)],
        0.0,
        false,
    );
    for _ in 0..5 {
        opt_full.zero_grad();
        let y = m_uninterrupted.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt_full.step()?;
    }

    // 3 steps -> export JSON + Safetensors -> fresh load -> 2 more steps
    let m_part1 = ImportedModule::from_program_and_weights(prog, &weights)?;
    let mut opt1 = Sgd::new(
        vec![ParamGroup::new(m_part1.parameters(), 0.05, 0.0)],
        0.0,
        false,
    );
    for _ in 0..3 {
        opt1.zero_grad();
        let y = m_part1.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt1.step()?;
    }

    let dir = tempfile::tempdir()?;
    let ir_p = dir.path().join("cont.json");
    let st_p = dir.path().join("cont.safetensors");
    write_bytes(&ir_p, m_part1.program().to_json_pretty()?.as_bytes());
    m_part1.save_weights(&st_p)?;

    let m_part2 = ImportedModule::load_from_files(dev, &ir_p, &st_p)?;
    let mut opt2 = Sgd::new(
        vec![ParamGroup::new(m_part2.parameters(), 0.05, 0.0)],
        0.0,
        false,
    );
    for _ in 0..2 {
        opt2.zero_grad();
        let y = m_part2.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt2.step()?;
    }

    let y_full = m_uninterrupted
        .forward_single(&Variable::constant(x.clone()))?
        .data()
        .to_vec_f32()?;
    let y_cont = m_part2
        .forward_single(&Variable::constant(x))?
        .data()
        .to_vec_f32()?;
    assert_allclose("retrain_continuation", &y_cont, &y_full, 1e-6);
    Ok(())
}

#[test]
fn rt_all_unary_and_activation_ops_grad_and_reimport_parity() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "all_unary".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4])],
        params: vec![param("w", vec![4, 4]), param("b", vec![4])],
        buffers: vec![],
        nodes: vec![
            node("lin", "aten.linear", vec![nref("x"), nref("w"), nref("b")]),
            node("u_neg", "aten.neg", vec![nref("lin")]),
            node("u_abs", "aten.abs", vec![nref("u_neg")]),
            node(
                "u_pos",
                "aten.add",
                vec![nref("u_abs"), NodeArg::Float(1.0)],
            ),
            node("u_sqrt", "aten.sqrt", vec![nref("u_pos")]),
            node("u_rsqrt", "aten.rsqrt", vec![nref("u_pos")]),
            node("u_log", "aten.log", vec![nref("u_pos")]),
            node("u_exp", "aten.exp", vec![nref("u_rsqrt")]),
            node(
                "u_pow",
                "aten.pow",
                vec![nref("u_sqrt"), NodeArg::Float(1.5)],
            ),
            node("a_relu", "aten.relu", vec![nref("lin")]),
            node(
                "a_lrelu",
                "aten.leaky_relu",
                vec![nref("lin"), NodeArg::Float(0.2)],
            ),
            node("a_gelu", "aten.gelu", vec![nref("a_lrelu")]),
            node("a_silu", "aten.silu", vec![nref("a_gelu")]),
            node("a_tanh", "aten.tanh", vec![nref("a_silu")]),
            node("a_sig", "aten.sigmoid", vec![nref("a_tanh")]),
            node("a_sp", "aten.softplus", vec![nref("a_sig")]),
            node("a_sm", "aten.softmax", vec![nref("a_sp"), NodeArg::Int(-1)]),
            node(
                "a_lsm",
                "aten.log_softmax",
                vec![nref("a_sp"), NodeArg::Int(-1)],
            ),
            node("s1", "aten.add", vec![nref("u_exp"), nref("u_pow")]),
            node("s2", "aten.add", vec![nref("s1"), nref("u_log")]),
            node("s3", "aten.add", vec![nref("s2"), nref("a_relu")]),
            node("s4", "aten.add", vec![nref("s3"), nref("a_sm")]),
            node("out", "aten.add", vec![nref("s4"), nref("a_lsm")]),
        ],
        outputs: vec!["out".to_owned()],
    };
    let weights = deterministic_weights(dev, &prog, 8201)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(8202, 8, 0.5), [2, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(8203, 8, 0.5), [2, 4])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.02,
        1e-3,
    ));
    for _ in 0..3 {
        opt.zero_grad();
        let y = module.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt.step()?;
    }
    verify_export_reimport_parity_single("all_unary", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_structural_ops_narrow_cat_permute_unsqueeze_squeeze_train_reimport() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "structural_rt".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 6])],
        params: vec![param("w", vec![6, 6]), param("b", vec![6])],
        buffers: vec![],
        nodes: vec![
            node("h", "aten.linear", vec![nref("x"), nref("w"), nref("b")]),
            node("u", "aten.unsqueeze", vec![nref("h"), NodeArg::Int(1)]), // [2, 1, 6]
            node(
                "p",
                "aten.permute",
                vec![nref("u"), NodeArg::IntList(vec![0, 2, 1])],
            ), // [2, 6, 1]
            node("sq", "aten.squeeze", vec![nref("p"), NodeArg::Int(2)]),  // [2, 6]
            node(
                "left",
                "aten.narrow",
                vec![
                    nref("sq"),
                    NodeArg::Int(1),
                    NodeArg::Int(0),
                    NodeArg::Int(3),
                ],
            ),
            node(
                "right",
                "aten.narrow",
                vec![
                    nref("sq"),
                    NodeArg::Int(1),
                    NodeArg::Int(3),
                    NodeArg::Int(3),
                ],
            ),
            node(
                "joined",
                "aten.cat",
                vec![
                    NodeArg::NodeList(vec!["right".to_owned(), "left".to_owned()]),
                    NodeArg::Int(1),
                ],
            ),
            node(
                "v",
                "aten.view",
                vec![nref("joined"), NodeArg::IntList(vec![2, 2, 3])],
            ),
            node(
                "summed",
                "aten.sum",
                vec![nref("v"), NodeArg::Int(1), NodeArg::Bool(false)],
            ),
        ],
        outputs: vec!["summed".to_owned()],
    };
    let weights = deterministic_weights(dev, &prog, 8301)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(8302, 12, 0.8), [2, 6])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(8303, 6, 0.5), [2, 3])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.03,
        1e-3,
    ));
    for _ in 0..5 {
        opt.zero_grad();
        let y = module.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt.step()?;
    }
    verify_export_reimport_parity_single("structural_rt", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_addmm_bmm_and_scalar_arithmetic_train_reimport() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "linalg_rt".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4])],
        params: vec![
            param("bias", vec![4]),
            param("w_mm", vec![4, 4]),
            param("w_bmm", vec![2, 2, 2]),
        ],
        buffers: vec![],
        nodes: vec![
            node(
                "m1",
                "aten.addmm",
                vec![nref("bias"), nref("x"), nref("w_mm")],
            ),
            node("s1", "aten.sub", vec![nref("m1"), NodeArg::Float(0.25)]),
            node("s2", "aten.div", vec![nref("s1"), NodeArg::Float(2.0)]),
            node(
                "r3",
                "aten.reshape",
                vec![nref("s2"), NodeArg::IntList(vec![2, 2, 2])],
            ),
            node("b", "aten.bmm", vec![nref("r3"), nref("w_bmm")]),
            node(
                "out",
                "aten.reshape",
                vec![nref("b"), NodeArg::IntList(vec![2, 4])],
            ),
        ],
        outputs: vec!["out".to_owned()],
    };
    let weights = deterministic_weights(dev, &prog, 8401)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(8402, 8, 0.8), [2, 4])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(8403, 8, 0.4), [2, 4])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.03,
        1e-3,
    ));
    for _ in 0..5 {
        opt.zero_grad();
        let y = module.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt.step()?;
    }
    verify_export_reimport_parity_single("linalg_rt", dev, &module, &x, &target, 1e-6)
}

#[test]
fn rt_max_pool2d_conv2d_grouped_dilated_train_reimport() -> TestResult {
    let dev = cpu_dev();
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "grouped_dilated_cnn".to_owned(),
        inputs: vec![inp_f32("x", vec![2, 4, 8, 8])],
        params: vec![
            param("dw_w", vec![4, 2, 3, 3]), // groups=2: 4 out, 4/2=2 in per group
            param("dw_b", vec![4]),
            param("ln_gamma", vec![4]),
        ],
        buffers: vec![],
        nodes: vec![
            node_attrs(
                "c",
                "aten.conv2d",
                vec![nref("x"), nref("dw_w"), nref("dw_b")],
                vec![
                    ("stride", AttrValue::IntList(vec![1, 1])),
                    ("padding", AttrValue::IntList(vec![2, 2])),
                    ("dilation", AttrValue::IntList(vec![2, 2])),
                    ("groups", AttrValue::Int(2)),
                ],
            ),
            node("r", "aten.relu", vec![nref("c")]),
            node_attrs(
                "mp",
                "aten.max_pool2d",
                vec![nref("r")],
                vec![
                    ("kernelSize", AttrValue::IntList(vec![2, 2])),
                    ("stride", AttrValue::IntList(vec![2, 2])),
                ],
            ),
            node(
                "mean_hw",
                "aten.mean",
                vec![nref("mp"), NodeArg::IntList(vec![2, 2])],
            ),
            node_attrs(
                "out",
                "aten.layer_norm",
                vec![nref("mean_hw"), nref("ln_gamma"), NodeArg::None],
                vec![("eps", AttrValue::Float(1e-5))],
            ),
        ],
        outputs: vec!["out".to_owned()],
    };
    let weights = deterministic_weights(dev, &prog, 8501)?;
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let x = Tensor::from_slice_f32(dev, &det_vec(8502, 2 * 4 * 8 * 8, 0.7), [2, 4, 8, 8])?;
    let target = Tensor::from_slice_f32(dev, &det_vec(8503, 8, 0.5), [2, 4])?;

    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        module.parameters(),
        0.02,
        1e-3,
    ));
    for _ in 0..5 {
        opt.zero_grad();
        let y = module.forward_single(&Variable::constant(x.clone()))?;
        mse_loss(&y, &Variable::constant(target.clone()))?.backward()?;
        opt.step()?;
    }
    verify_export_reimport_parity_single("grouped_dilated_cnn", dev, &module, &x, &target, 1e-6)
}

// ============================================================================
// Section C: Cross-Device CPU <-> Metal Roundtrip (~10 tests, macOS non-CUDA)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::{Arc, OnceLock};

    use tensa_metal::MetalContext;

    use super::*;

    fn metal_dev() -> &'static Device<MetalContext> {
        static DEV: OnceLock<Device<MetalContext>> = OnceLock::new();
        DEV.get_or_init(|| Device::new(Arc::new(MetalContext::new().expect("metal"))).expect("dev"))
    }

    #[allow(clippy::too_many_arguments)]
    fn cross_device_check_single<B1: PrimBackend, B2: PrimBackend>(
        label: &str,
        src_mod: &ImportedModule<B1>,
        dst_dev: &Device<B2>,
        x_vals: &[f32],
        x_shape: &[usize],
        t_vals: &[f32],
        t_shape: &[usize],
        src_dev: &Device<B1>,
        tol: f32,
    ) -> TestResult<()> {
        let dir = tempfile::tempdir()?;
        let ir_p = dir.path().join("cross.json");
        let st_p = dir.path().join("cross.safetensors");
        write_bytes(&ir_p, src_mod.program().to_json_pretty()?.as_bytes());
        src_mod.save_weights(&st_p)?;

        let x1 = Tensor::from_slice_f32(src_dev, x_vals, x_shape)?;
        let t1 = Tensor::from_slice_f32(src_dev, t_vals, t_shape)?;
        let (out1, g1) = eval_forward_and_grads_single(src_mod, &x1, &t1)?;

        let dst_mod = ImportedModule::load_from_files(dst_dev, &ir_p, &st_p)?;
        let x2 = Tensor::from_slice_f32(dst_dev, x_vals, x_shape)?;
        let t2 = Tensor::from_slice_f32(dst_dev, t_vals, t_shape)?;
        let (out2, g2) = eval_forward_and_grads_single(&dst_mod, &x2, &t2)?;

        assert_allclose(&format!("{label}.forward"), &out2, &out1, tol);
        assert_eq!(g1.len(), g2.len());
        for (k, v1) in &g1 {
            assert_allclose(&format!("{label}.grad.{k}"), &g2[k], v1, tol);
        }
        Ok(())
    }

    #[test]
    fn metal_rt_train_cpu_export_load_metal_residual_mlp_parity() -> TestResult {
        let cdev = cpu_dev();
        let mdev = metal_dev();
        let prog = build_residual_mlp_program();
        let weights = deterministic_weights(cdev, &prog, 9001)?;
        let m_cpu = ImportedModule::from_program_and_weights(prog, &weights)?;

        let xv = det_vec(9002, 16, 0.9);
        let tv = det_vec(9003, 12, 0.4);
        let xc = Tensor::from_slice_f32(cdev, &xv, [4, 4])?;
        let tc = Tensor::from_slice_f32(cdev, &tv, [4, 3])?;

        let mut opt = AdamW::new(ParamGroup::split_decay_groups(
            m_cpu.parameters(),
            0.03,
            1e-3,
        ));
        for _ in 0..5 {
            opt.zero_grad();
            let y = m_cpu.forward_single(&Variable::constant(xc.clone()))?;
            mse_loss(&y, &Variable::constant(tc.clone()))?.backward()?;
            opt.step()?;
        }

        cross_device_check_single(
            "cpu_to_metal_mlp",
            &m_cpu,
            mdev,
            &xv,
            &[4, 4],
            &tv,
            &[4, 3],
            cdev,
            1e-4,
        )
    }

    #[test]
    fn metal_rt_train_metal_export_load_cpu_residual_mlp_parity() -> TestResult {
        let cdev = cpu_dev();
        let mdev = metal_dev();
        let prog = build_residual_mlp_program();
        let weights = deterministic_weights(mdev, &prog, 9101)?;
        let m_gpu = ImportedModule::from_program_and_weights(prog, &weights)?;

        let xv = det_vec(9102, 16, 0.9);
        let tv = det_vec(9103, 12, 0.4);
        let xm = Tensor::from_slice_f32(mdev, &xv, [4, 4])?;
        let tm = Tensor::from_slice_f32(mdev, &tv, [4, 3])?;

        let mut opt = AdamW::new(ParamGroup::split_decay_groups(
            m_gpu.parameters(),
            0.03,
            1e-3,
        ));
        for _ in 0..5 {
            opt.zero_grad();
            let y = m_gpu.forward_single(&Variable::constant(xm.clone()))?;
            mse_loss(&y, &Variable::constant(tm.clone()))?.backward()?;
            opt.step()?;
        }

        cross_device_check_single(
            "metal_to_cpu_mlp",
            &m_gpu,
            cdev,
            &xv,
            &[4, 4],
            &tv,
            &[4, 3],
            mdev,
            1e-4,
        )
    }

    #[test]
    fn metal_rt_train_metal_muon_5steps_export_load_cpu_parity() -> TestResult {
        let cdev = cpu_dev();
        let mdev = metal_dev();
        let prog = build_residual_mlp_program();
        let weights = deterministic_weights(mdev, &prog, 9201)?;
        let m_gpu = ImportedModule::from_program_and_weights(prog, &weights)?;

        let xv = det_vec(9202, 16, 0.8);
        let tv = det_vec(9203, 12, 0.4);
        let xm = Tensor::from_slice_f32(mdev, &xv, [4, 4])?;
        let tm = Tensor::from_slice_f32(mdev, &tv, [4, 3])?;

        let mut opt = Muon::new(ParamGroup::split_decay_groups(
            m_gpu.parameters(),
            0.03,
            1e-4,
        ));
        for _ in 0..5 {
            opt.zero_grad();
            let y = m_gpu.forward_single(&Variable::constant(xm.clone()))?;
            mse_loss(&y, &Variable::constant(tm.clone()))?.backward()?;
            opt.step()?;
        }

        cross_device_check_single(
            "metal_muon_to_cpu",
            &m_gpu,
            cdev,
            &xv,
            &[4, 4],
            &tv,
            &[4, 3],
            mdev,
            1e-4,
        )
    }

    #[test]
    fn metal_rt_cnn2d_conv_pool_metal_train_export_load_cpu_parity() -> TestResult {
        let cdev = cpu_dev();
        let mdev = metal_dev();
        let prog = build_cnn2d_program();
        let weights = deterministic_weights(mdev, &prog, 9301)?;
        let m_gpu = ImportedModule::from_program_and_weights(prog, &weights)?;

        let xv = det_vec(9302, 2 * 2 * 8 * 8, 0.7);
        let tv = det_vec(9303, 6, 0.4);
        let xm = Tensor::from_slice_f32(mdev, &xv, [2, 2, 8, 8])?;
        let tm = Tensor::from_slice_f32(mdev, &tv, [2, 3])?;

        let mut opt = AdamW::new(ParamGroup::split_decay_groups(
            m_gpu.parameters(),
            0.02,
            1e-3,
        ));
        for _ in 0..3 {
            opt.zero_grad();
            let y = m_gpu.forward_single(&Variable::constant(xm.clone()))?;
            mse_loss(&y, &Variable::constant(tm.clone()))?.backward()?;
            opt.step()?;
        }

        cross_device_check_single(
            "metal_cnn2d_to_cpu",
            &m_gpu,
            cdev,
            &xv,
            &[2, 2, 8, 8],
            &tv,
            &[2, 3],
            mdev,
            1e-4,
        )
    }

    #[test]
    fn metal_rt_conv1d_residual_metal_train_export_load_cpu_parity() -> TestResult {
        let cdev = cpu_dev();
        let mdev = metal_dev();
        let prog = build_conv1d_residual_program();
        let weights = deterministic_weights(mdev, &prog, 9401)?;
        let m_gpu = ImportedModule::from_program_and_weights(prog, &weights)?;

        let xv = det_vec(9402, 2 * 3 * 12, 0.6);
        let tv = det_vec(9403, 6, 0.4);
        let xm = Tensor::from_slice_f32(mdev, &xv, [2, 3, 12])?;
        let tm = Tensor::from_slice_f32(mdev, &tv, [2, 3])?;

        let mut opt = AdamW::new(ParamGroup::split_decay_groups(
            m_gpu.parameters(),
            0.02,
            1e-3,
        ));
        for _ in 0..3 {
            opt.zero_grad();
            let y = m_gpu.forward_single(&Variable::constant(xm.clone()))?;
            mse_loss(&y, &Variable::constant(tm.clone()))?.backward()?;
            opt.step()?;
        }

        cross_device_check_single(
            "metal_conv1d_to_cpu",
            &m_gpu,
            cdev,
            &xv,
            &[2, 3, 12],
            &tv,
            &[2, 3],
            mdev,
            1e-4,
        )
    }

    #[test]
    fn metal_rt_transformer_embedding_sdpa_swiglu_metal_train_export_load_cpu_parity() -> TestResult
    {
        let cdev = cpu_dev();
        let mdev = metal_dev();
        let prog = build_mini_transformer_program();
        let weights = deterministic_weights(mdev, &prog, 9501)?;
        let m_gpu = ImportedModule::from_program_and_weights(prog, &weights)?;

        let tok_vals = [1i32, 3, 7, 11, 2, 5, 9, 14];
        let tv = det_vec(9502, 2 * 4 * 6, 0.4);
        let mut int_m = BTreeMap::new();
        int_m.insert(
            "tokens".to_owned(),
            Tensor::from_slice_i32(mdev, &tok_vals, [2, 4])?,
        );
        let tm = Tensor::from_slice_f32(mdev, &tv, [2, 4, 6])?;

        let mut opt = AdamW::new(ParamGroup::split_decay_groups(
            m_gpu.parameters(),
            0.02,
            1e-3,
        ));
        for _ in 0..3 {
            opt.zero_grad();
            let y = &m_gpu.forward(&BTreeMap::new(), &int_m)?[0];
            mse_loss(y, &Variable::constant(tm.clone()))?.backward()?;
            opt.step()?;
        }

        let dir = tempfile::tempdir()?;
        let ir_p = dir.path().join("tfm_m.json");
        let st_p = dir.path().join("tfm_m.safetensors");
        write_bytes(&ir_p, m_gpu.program().to_json_pretty()?.as_bytes());
        m_gpu.save_weights(&st_p)?;

        // Forward + grads on Metal
        let mut named_m = BTreeMap::new();
        m_gpu.named_parameters("", &mut named_m);
        for p in named_m.values() {
            p.zero_grad();
        }
        let y_m = &m_gpu.forward(&BTreeMap::new(), &int_m)?[0];
        mse_loss(y_m, &Variable::constant(tm))?.backward()?;
        let out_m = y_m.data().to_vec_f32()?;

        // Load on CPU and compare forward + grads
        let m_cpu = ImportedModule::load_from_files(cdev, &ir_p, &st_p)?;
        let mut int_c = BTreeMap::new();
        int_c.insert(
            "tokens".to_owned(),
            Tensor::from_slice_i32(cdev, &tok_vals, [2, 4])?,
        );
        let tc = Tensor::from_slice_f32(cdev, &tv, [2, 4, 6])?;
        let y_c = &m_cpu.forward(&BTreeMap::new(), &int_c)?[0];
        mse_loss(y_c, &Variable::constant(tc))?.backward()?;
        let out_c = y_c.data().to_vec_f32()?;

        assert_allclose("metal_tfm.forward", &out_c, &out_m, 1e-4);
        let mut named_c = BTreeMap::new();
        m_cpu.named_parameters("", &mut named_c);
        for (k, pm) in named_m {
            let gm = pm.grad().unwrap().to_vec_f32()?;
            let gc = named_c[&k].grad().unwrap().to_vec_f32()?;
            assert_allclose(&format!("metal_tfm.grad.{k}"), &gc, &gm, 2e-4);
        }
        Ok(())
    }

    #[test]
    fn metal_rt_amp_dynamic_loss_scaling_on_metal_export_load_cpu() -> TestResult {
        let cdev = cpu_dev();
        let mdev = metal_dev();
        let prog = build_residual_mlp_program();
        let weights = deterministic_weights(mdev, &prog, 9601)?;
        let m_gpu = ImportedModule::from_program_and_weights(prog, &weights)?;

        let xv = det_vec(9602, 16, 0.7);
        let tv = det_vec(9603, 12, 0.3);
        let xm = Tensor::from_slice_f32(mdev, &xv, [4, 4])?;
        let tm = Tensor::from_slice_f32(mdev, &tv, [4, 3])?;

        let params = m_gpu.parameters();
        let mut opt = AdamW::new(ParamGroup::split_decay_groups(params.clone(), 0.02, 1e-3));
        let mut scaler = SimGradScaler::new(256.0, 2);

        for step in 0..4 {
            opt.zero_grad();
            let loss = mse_loss(
                &m_gpu.forward_single(&Variable::constant(xm.clone()))?,
                &Variable::constant(tm.clone()),
            )?;
            loss.mul_scalar(scaler.scale)?.backward()?;
            if step == 1 {
                params[0]
                    .var()
                    .set_grad(Some(Tensor::full(mdev, params[0].shape(), f32::NAN)?));
                assert!(!scaler.unscale_and_step(&params, &mut opt, Some(1.0))?);
            } else {
                assert!(scaler.unscale_and_step(&params, &mut opt, Some(1.0))?);
            }
        }
        assert_eq!(scaler.skipped_steps, 1);

        cross_device_check_single(
            "metal_amp_to_cpu",
            &m_gpu,
            cdev,
            &xv,
            &[4, 4],
            &tv,
            &[4, 3],
            mdev,
            1e-4,
        )
    }

    #[test]
    fn metal_rt_clone_shared_training_flag_and_dropout_on_metal() -> TestResult {
        let cdev = cpu_dev();
        let mdev = metal_dev();
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "metal_clone".to_owned(),
            inputs: vec![inp_f32("x", vec![4, 8])],
            params: vec![param("w", vec![8, 8]), param("b", vec![8])],
            buffers: vec![],
            nodes: vec![
                node("h", "aten.linear", vec![nref("x"), nref("w"), nref("b")]),
                node("out", "aten.dropout", vec![nref("h"), NodeArg::Float(0.5)]),
            ],
            outputs: vec!["out".to_owned()],
        };
        let weights = deterministic_weights(mdev, &prog, 9701)?;
        let m1 = ImportedModule::from_program_and_weights(prog, &weights)?;
        let m2 = m1.clone();
        m2.set_training(false);

        let xv = det_vec(9702, 32, 0.8);
        let xm = Tensor::from_slice_f32(mdev, &xv, [4, 8])?;
        let y1 = m1
            .forward_single(&Variable::constant(xm.clone()))?
            .data()
            .to_vec_f32()?;
        let y2 = m2
            .forward_single(&Variable::constant(xm))?
            .data()
            .to_vec_f32()?;
        assert_allclose("metal_clone_eval", &y2, &y1, 1e-6);

        // Export and verify CPU eval parity
        let dir = tempfile::tempdir()?;
        let ir_p = dir.path().join("mc.json");
        let st_p = dir.path().join("mc.safetensors");
        write_bytes(&ir_p, m1.program().to_json_pretty()?.as_bytes());
        m1.save_weights(&st_p)?;
        let m_cpu = ImportedModule::load_from_files(cdev, &ir_p, &st_p)?;
        m_cpu.set_training(false);
        let y_cpu = m_cpu
            .forward_single(&Variable::constant(Tensor::from_slice_f32(
                cdev,
                &xv,
                [4, 8],
            )?))?
            .data()
            .to_vec_f32()?;
        assert_allclose("metal_clone_vs_cpu", &y_cpu, &y1, 1e-4);
        Ok(())
    }

    #[test]
    fn metal_rt_all_elementwise_activations_and_norms_cpu_vs_metal_parity() -> TestResult {
        let cdev = cpu_dev();
        let mdev = metal_dev();
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "metal_acts".to_owned(),
            inputs: vec![inp_f32("x", vec![2, 4])],
            params: vec![
                param("w", vec![4, 4]),
                param("ln_gamma", vec![4]),
                param("rms_gamma", vec![4]),
            ],
            buffers: vec![],
            nodes: vec![
                node(
                    "h",
                    "aten.linear",
                    vec![nref("x"), nref("w"), NodeArg::None],
                ),
                node("a1", "aten.relu", vec![nref("h")]),
                node(
                    "a2",
                    "aten.leaky_relu",
                    vec![nref("h"), NodeArg::Float(0.1)],
                ),
                node("a3", "aten.gelu", vec![nref("a2")]),
                node("a4", "aten.silu", vec![nref("a3")]),
                node("a5", "aten.tanh", vec![nref("a4")]),
                node("a6", "aten.sigmoid", vec![nref("a5")]),
                node("a7", "aten.softplus", vec![nref("a6")]),
                node("sm", "aten.softmax", vec![nref("a7"), NodeArg::Int(-1)]),
                node(
                    "lsm",
                    "aten.log_softmax",
                    vec![nref("a7"), NodeArg::Int(-1)],
                ),
                node("comb", "aten.add", vec![nref("a1"), nref("sm")]),
                node("comb2", "aten.add", vec![nref("comb"), nref("lsm")]),
                node_attrs(
                    "ln",
                    "aten.layer_norm",
                    vec![nref("comb2"), nref("ln_gamma"), NodeArg::None],
                    vec![("eps", AttrValue::Float(1e-5))],
                ),
                node_attrs(
                    "out",
                    "aten.rms_norm",
                    vec![nref("ln"), nref("rms_gamma")],
                    vec![("eps", AttrValue::Float(1e-5))],
                ),
            ],
            outputs: vec!["out".to_owned()],
        };
        let weights = deterministic_weights(cdev, &prog, 9801)?;
        let m_cpu = ImportedModule::from_program_and_weights(prog, &weights)?;
        let xv = det_vec(9802, 8, 0.7);
        let tv = det_vec(9803, 8, 0.4);

        cross_device_check_single(
            "metal_acts_norms",
            &m_cpu,
            mdev,
            &xv,
            &[2, 4],
            &tv,
            &[2, 4],
            cdev,
            1e-4,
        )
    }

    #[test]
    fn metal_rt_structural_ops_and_addmm_bmm_cpu_vs_metal_parity() -> TestResult {
        let cdev = cpu_dev();
        let mdev = metal_dev();
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "metal_struct".to_owned(),
            inputs: vec![inp_f32("x", vec![2, 4])],
            params: vec![
                param("bias", vec![4]),
                param("w_mm", vec![4, 4]),
                param("w_bmm", vec![2, 2, 2]),
            ],
            buffers: vec![],
            nodes: vec![
                node(
                    "m",
                    "aten.addmm",
                    vec![nref("bias"), nref("x"), nref("w_mm")],
                ),
                node("u", "aten.unsqueeze", vec![nref("m"), NodeArg::Int(1)]),
                node(
                    "p",
                    "aten.permute",
                    vec![nref("u"), NodeArg::IntList(vec![0, 2, 1])],
                ),
                node("sq", "aten.squeeze", vec![nref("p"), NodeArg::Int(2)]),
                node(
                    "l",
                    "aten.narrow",
                    vec![
                        nref("sq"),
                        NodeArg::Int(1),
                        NodeArg::Int(0),
                        NodeArg::Int(2),
                    ],
                ),
                node(
                    "r",
                    "aten.narrow",
                    vec![
                        nref("sq"),
                        NodeArg::Int(1),
                        NodeArg::Int(2),
                        NodeArg::Int(2),
                    ],
                ),
                node(
                    "c",
                    "aten.cat",
                    vec![
                        NodeArg::NodeList(vec!["r".to_owned(), "l".to_owned()]),
                        NodeArg::Int(1),
                    ],
                ),
                node(
                    "r3",
                    "aten.reshape",
                    vec![nref("c"), NodeArg::IntList(vec![2, 2, 2])],
                ),
                node("b", "aten.bmm", vec![nref("r3"), nref("w_bmm")]),
                node(
                    "out",
                    "aten.sum",
                    vec![nref("b"), NodeArg::Int(1), NodeArg::Bool(false)],
                ),
            ],
            outputs: vec!["out".to_owned()],
        };
        let weights = deterministic_weights(cdev, &prog, 9901)?;
        let m_cpu = ImportedModule::from_program_and_weights(prog, &weights)?;
        let xv = det_vec(9902, 8, 0.8);
        let tv = det_vec(9903, 4, 0.4);

        cross_device_check_single(
            "metal_struct_bmm",
            &m_cpu,
            mdev,
            &xv,
            &[2, 4],
            &tv,
            &[2, 2],
            cdev,
            1e-4,
        )
    }
}
