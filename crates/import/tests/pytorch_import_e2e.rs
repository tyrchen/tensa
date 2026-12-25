//! End-to-End CPU & Apple Metal Tests for `tensa-import` (PyTorch `torch.export` ATen Core IR
//! loading, forward exactness, AdamW backward training convergence, and Safetensors round-trip)
//! (`clade:DES-497`, M5-PR1).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use tensa_autograd::Variable;
use tensa_import::{
    AttrValue, ExportedInput, ExportedNode, ExportedParam, ExportedProgram, ImportedModule, NodeArg,
};
use tensa_nn::Module;
use tensa_optim::{AdamW, Optimizer, ParamGroup};
use tensa_tensor::{Device, PrimBackend, Tensor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn build_mlp_program() -> ExportedProgram {
    ExportedProgram {
        format_version: 1,
        model_name: "pytorch_exported_mlp".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![4, 8],
            dtype: "f32".to_owned(),
        }],
        params: vec![
            ExportedParam {
                name: "w1".to_owned(),
                safetensors_key: Some("fc1.weight".to_owned()),
                shape: vec![16, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "b1".to_owned(),
                safetensors_key: Some("fc1.bias".to_owned()),
                shape: vec![16],
                requires_grad: true,
            },
            ExportedParam {
                name: "ln_w".to_owned(),
                safetensors_key: Some("norm.weight".to_owned()),
                shape: vec![16],
                requires_grad: true,
            },
            ExportedParam {
                name: "ln_b".to_owned(),
                safetensors_key: Some("norm.bias".to_owned()),
                shape: vec![16],
                requires_grad: true,
            },
            ExportedParam {
                name: "w2".to_owned(),
                safetensors_key: Some("fc2.weight".to_owned()),
                shape: vec![4, 16],
                requires_grad: true,
            },
            ExportedParam {
                name: "b2".to_owned(),
                safetensors_key: Some("fc2.bias".to_owned()),
                shape: vec![4],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![
            ExportedNode {
                name: "h1".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("x".to_owned()),
                    NodeArg::Node("w1".to_owned()),
                    NodeArg::Node("b1".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "h1_ln".to_owned(),
                op: "aten.layer_norm.default".to_owned(),
                args: vec![
                    NodeArg::Node("h1".to_owned()),
                    NodeArg::Node("ln_w".to_owned()),
                    NodeArg::Node("ln_b".to_owned()),
                ],
                attrs: BTreeMap::from([("eps".to_owned(), AttrValue::Float(1e-5))]),
            },
            ExportedNode {
                name: "h1_act".to_owned(),
                op: "aten.gelu.default".to_owned(),
                args: vec![NodeArg::Node("h1_ln".to_owned())],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "out".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("h1_act".to_owned()),
                    NodeArg::Node("w2".to_owned()),
                    NodeArg::Node("b2".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
        ],
        outputs: vec!["out".to_owned()],
    }
}

fn build_conv_classifier_program() -> ExportedProgram {
    ExportedProgram {
        format_version: 1,
        model_name: "pytorch_exported_convnet".to_owned(),
        inputs: vec![ExportedInput {
            name: "img".to_owned(),
            shape: vec![2, 3, 6, 6],
            dtype: "f32".to_owned(),
        }],
        params: vec![
            ExportedParam {
                name: "conv_w".to_owned(),
                safetensors_key: None,
                shape: vec![8, 3, 3, 3],
                requires_grad: true,
            },
            ExportedParam {
                name: "conv_b".to_owned(),
                safetensors_key: None,
                shape: vec![8],
                requires_grad: true,
            },
            ExportedParam {
                name: "head_w".to_owned(),
                safetensors_key: None,
                shape: vec![4, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "head_b".to_owned(),
                safetensors_key: None,
                shape: vec![4],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![
            ExportedNode {
                name: "c1".to_owned(),
                op: "aten.conv2d.default".to_owned(),
                args: vec![
                    NodeArg::Node("img".to_owned()),
                    NodeArg::Node("conv_w".to_owned()),
                    NodeArg::Node("conv_b".to_owned()),
                ],
                attrs: BTreeMap::from([
                    ("stride".to_owned(), AttrValue::IntList(vec![1, 1])),
                    ("padding".to_owned(), AttrValue::IntList(vec![1, 1])),
                ]),
            },
            ExportedNode {
                name: "act".to_owned(),
                op: "aten.silu.default".to_owned(),
                args: vec![NodeArg::Node("c1".to_owned())],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "pool".to_owned(),
                op: "aten.adaptive_avg_pool2d.default".to_owned(),
                args: vec![
                    NodeArg::Node("act".to_owned()),
                    NodeArg::IntList(vec![1, 1]),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "flat".to_owned(),
                op: "aten.reshape.default".to_owned(),
                args: vec![
                    NodeArg::Node("pool".to_owned()),
                    NodeArg::IntList(vec![2, -1]),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "logits".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("flat".to_owned()),
                    NodeArg::Node("head_w".to_owned()),
                    NodeArg::Node("head_b".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
        ],
        outputs: vec!["logits".to_owned()],
    }
}

fn build_transformer_program() -> ExportedProgram {
    ExportedProgram {
        format_version: 1,
        model_name: "pytorch_exported_transformer".to_owned(),
        inputs: vec![ExportedInput {
            name: "ids".to_owned(),
            shape: vec![2, 4],
            dtype: "i32".to_owned(),
        }],
        params: vec![
            ExportedParam {
                name: "emb_w".to_owned(),
                safetensors_key: None,
                shape: vec![16, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "rms_w".to_owned(),
                safetensors_key: None,
                shape: vec![8],
                requires_grad: true,
            },
            ExportedParam {
                name: "wq".to_owned(),
                safetensors_key: None,
                shape: vec![8, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "wk".to_owned(),
                safetensors_key: None,
                shape: vec![8, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "wv".to_owned(),
                safetensors_key: None,
                shape: vec![8, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "wo".to_owned(),
                safetensors_key: None,
                shape: vec![16, 8],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![
            ExportedNode {
                name: "x".to_owned(),
                op: "aten.embedding.default".to_owned(),
                args: vec![
                    NodeArg::Node("emb_w".to_owned()),
                    NodeArg::Node("ids".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "xn".to_owned(),
                op: "aten.rms_norm.default".to_owned(),
                args: vec![
                    NodeArg::Node("x".to_owned()),
                    NodeArg::Node("rms_w".to_owned()),
                ],
                attrs: BTreeMap::from([("eps".to_owned(), AttrValue::Float(1e-5))]),
            },
            ExportedNode {
                name: "q0".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("xn".to_owned()),
                    NodeArg::Node("wq".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "k0".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("xn".to_owned()),
                    NodeArg::Node("wk".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "v0".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("xn".to_owned()),
                    NodeArg::Node("wv".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "q".to_owned(),
                op: "aten.transpose.int".to_owned(),
                args: vec![
                    NodeArg::Node("q0".to_owned()),
                    NodeArg::Int(1),
                    NodeArg::Int(2),
                ],
                attrs: BTreeMap::new(),
            },
            // Reshape [B, S, 8] -> [B, 2, S, 4] via reshape + transpose
            ExportedNode {
                name: "q_r".to_owned(),
                op: "aten.reshape.default".to_owned(),
                args: vec![
                    NodeArg::Node("q0".to_owned()),
                    NodeArg::IntList(vec![2, 4, 2, 4]),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "q_h".to_owned(),
                op: "aten.transpose.int".to_owned(),
                args: vec![
                    NodeArg::Node("q_r".to_owned()),
                    NodeArg::Int(1),
                    NodeArg::Int(2),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "k_r".to_owned(),
                op: "aten.reshape.default".to_owned(),
                args: vec![
                    NodeArg::Node("k0".to_owned()),
                    NodeArg::IntList(vec![2, 4, 2, 4]),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "k_h".to_owned(),
                op: "aten.transpose.int".to_owned(),
                args: vec![
                    NodeArg::Node("k_r".to_owned()),
                    NodeArg::Int(1),
                    NodeArg::Int(2),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "v_r".to_owned(),
                op: "aten.reshape.default".to_owned(),
                args: vec![
                    NodeArg::Node("v0".to_owned()),
                    NodeArg::IntList(vec![2, 4, 2, 4]),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "v_h".to_owned(),
                op: "aten.transpose.int".to_owned(),
                args: vec![
                    NodeArg::Node("v_r".to_owned()),
                    NodeArg::Int(1),
                    NodeArg::Int(2),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "attn".to_owned(),
                op: "aten.scaled_dot_product_attention.default".to_owned(),
                args: vec![
                    NodeArg::Node("q_h".to_owned()),
                    NodeArg::Node("k_h".to_owned()),
                    NodeArg::Node("v_h".to_owned()),
                ],
                attrs: BTreeMap::from([("isCausal".to_owned(), AttrValue::Bool(true))]),
            },
            ExportedNode {
                name: "attn_t".to_owned(),
                op: "aten.transpose.int".to_owned(),
                args: vec![
                    NodeArg::Node("attn".to_owned()),
                    NodeArg::Int(1),
                    NodeArg::Int(2),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "attn_f".to_owned(),
                op: "aten.reshape.default".to_owned(),
                args: vec![
                    NodeArg::Node("attn_t".to_owned()),
                    NodeArg::IntList(vec![2, 4, 8]),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "res".to_owned(),
                op: "aten.add.Tensor".to_owned(),
                args: vec![
                    NodeArg::Node("x".to_owned()),
                    NodeArg::Node("attn_f".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "logits".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("res".to_owned()),
                    NodeArg::Node("wo".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
        ],
        outputs: vec!["logits".to_owned()],
    }
}

#[allow(clippy::disallowed_methods)]
fn run_import_suite<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    dev.manual_seed(777);

    // 1. Exported MLP: JSON + Safetensors disk load -> AdamW training -> Safetensors re-export ->
    //    reload parity!
    {
        let dir = tempfile::tempdir()?;
        let ir_path = dir.path().join("mlp.tensa_ir.json");
        let w_init_path = dir.path().join("mlp_init.safetensors");
        let w_trained_path = dir.path().join("mlp_trained.safetensors");

        let prog = build_mlp_program();
        std::fs::write(&ir_path, prog.to_json_pretty()?)?;
        let seed_mod = ImportedModule::from_program_random_init(dev, prog)?;
        seed_mod.save_weights(&w_init_path)?;

        let imported = ImportedModule::load_from_files(dev, &ir_path, &w_init_path)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(imported.parameters(), 2e-2, 0.0)]);
        let x = Variable::constant(Tensor::randn(dev, [4, 8])?);
        let target = Variable::constant(Tensor::randn(dev, [4, 4])?);

        let mut l0 = 0.0_f32;
        let mut l_last = 0.0_f32;
        for step in 0..20 {
            opt.zero_grad();
            let pred = imported.forward_single(&x)?;
            let loss = pred.mse_loss(&target)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            l_last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            l_last < l0 * 0.25,
            "Imported MLP must converge: first={l0:.4}, last={l_last:.4}"
        );

        // Save trained Safetensors and verify exact reload parity
        let pred_before = imported.forward_single(&x)?.data().to_vec_f32()?;
        imported.save_weights(&w_trained_path)?;
        let reloaded = ImportedModule::load_from_files(dev, &ir_path, &w_trained_path)?;
        let pred_after = reloaded.forward_single(&x)?.data().to_vec_f32()?;
        for (a, b) in pred_before.iter().zip(&pred_after) {
            assert!((a - b).abs() < 1e-5, "reload parity mismatch: {a} vs {b}");
        }
    }

    // 2. Exported 2D ConvNet Classifier: Conv2d -> SiLU -> AdaptiveAvgPool2d -> Reshape -> Linear
    {
        let conv_mod =
            ImportedModule::from_program_random_init(dev, build_conv_classifier_program())?;
        let mut opt = AdamW::new(vec![ParamGroup::new(conv_mod.parameters(), 3e-2, 0.0)]);
        let img = Variable::constant(Tensor::randn(dev, [2, 3, 6, 6])?);
        let labels = Tensor::from_slice_i32(dev, &[1, 3], [2])?;
        let mut c0 = 0.0_f32;
        let mut c_last = 0.0_f32;
        for step in 0..14 {
            opt.zero_grad();
            let logits = conv_mod.forward_single(&img)?;
            let loss = logits.cross_entropy_logits(&labels)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                c0 = lv;
            }
            c_last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            c_last < c0 * 0.35,
            "Imported ConvNet must converge: first={c0:.4}, last={c_last:.4}"
        );
    }

    // 3. Exported Causal Transformer: Embedding -> RMSNorm -> QKV -> Causal SDPA -> Residual -> LM
    //    Head
    {
        let tf_mod = ImportedModule::from_program_random_init(dev, build_transformer_program())?;
        let mut opt = AdamW::new(vec![ParamGroup::new(tf_mod.parameters(), 3e-2, 0.0)]);
        let ids = Tensor::from_slice_i32(dev, &[1, 2, 3, 4, 5, 6, 7, 8], [2, 4])?;
        let tgts = Tensor::from_slice_i32(dev, &[2, 3, 4, 5, 6, 7, 8, 9], [8])?;
        let mut int_in = BTreeMap::new();
        int_in.insert("ids".to_owned(), ids);

        let mut t0 = 0.0_f32;
        let mut t_last = 0.0_f32;
        for step in 0..16 {
            opt.zero_grad();
            let outs = tf_mod.forward(&BTreeMap::new(), &int_in)?;
            let loss = outs[0].reshape([8, 16])?.cross_entropy_logits(&tgts)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                t0 = lv;
            }
            t_last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            t_last < t0 * 0.4,
            "Imported Causal Transformer must converge: first={t0:.4}, last={t_last:.4}"
        );
    }

    Ok(())
}

#[test]
fn test_should_import_and_train_pytorch_aten_models_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_cpu::CpuContext::new()))?;
    run_import_suite(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_import_and_train_pytorch_aten_models_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    run_import_suite(&dev)
}
