//! End-to-end Phase 5 Verification (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.1 & PR-5.2):
//! - Gemma 4: `head_dim=512`, Partial RoPE, KV-Sharing Gradient Fan-in, `k_eq_v`, double-wide MLP,
//!   PLE backward, `final_logit_softcapping` CCE, and VisionTower (2D Axial RoPE + ClippedLinear)
//! - Nemotron-H: full hybrid `ME*-` schedule (Mamba-2 SSD + ReLU² Grouped-MoE + NoPE GQA + MLP)
//! - Qwen4: Hyper-Connections + Gated DeltaNet + QSA Sparse Attn + SwiGLU Grouped-MoE + ViT
//! - Unified `BackboneRegistry` across all 11+ model families
//!
//! Runs full finite-difference `gradcheck` (`cos >= 0.999`) on both CPU and Metal with zero
//! allocator leaks.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use tensa_autograd::{Variable, no_grad};
use tensa_core::{SyncAuditGuard, SyncAuditMode};
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    BackboneFamily, BackboneRegistry, CausalLmConfig, CausalLmFamily, Gemma4TrainConfig,
    Gemma4TrainModel, Gemma4VisionTrainConfig, Gemma4VisionTrainTower, LayerAttnKind,
    LayerAttnSpec, NemotronTrainConfig, NemotronTrainModel, Qwen4LayerKind, Qwen4TrainConfig,
    Qwen4TrainModel, Qwen4VisionTrainConfig, Qwen4VisionTrainTower, SubmodulePolicy,
    TrainableBackbone,
};
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na < 1e-18 && nb < 1e-18 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-18)
}

fn check_var_fd<B: PrimBackend + TrainBackend, F>(
    label: &str,
    dev: &Device<B>,
    var: &Variable<B>,
    sample_indices: &[usize],
    eps: f32,
    mut eval_loss: F,
) where
    F: FnMut() -> f32,
{
    let grad = var
        .grad()
        .unwrap_or_else(|| panic!("{label}: missing gradient"))
        .to_vec_f32()
        .expect("grad f32");
    let orig = var.data().to_vec_f32().expect("param f32");
    let dims = var.data().dims().to_vec();
    let copy_ops = Arc::new(dev.backend().load_gemma4_bwd_ops().expect("copy ops"));
    let write_var = |vals: &[f32]| {
        let src = Tensor::from_slice_f32(dev, vals, dims.clone()).expect("src");
        let ops = Arc::clone(&copy_ops);
        let p = tensa_ops::ClampActParams {
            count: vals.len() as u32,
            min_val: -1e38,
            max_val: 1e38,
            _pad0: 0,
        };
        dev.enqueue_custom(&[&src], &[var.data()], move |batch, r, w| {
            ops.clamp_act_fwd(batch, r[0], w[0], p)?;
            Ok(())
        })
        .expect("copy var");
    };

    let mut analytic = Vec::with_capacity(sample_indices.len());
    let mut fd = Vec::with_capacity(sample_indices.len());
    for &idx in sample_indices {
        if idx >= orig.len() {
            continue;
        }
        analytic.push(grad[idx]);
        let mut p_plus = orig.clone();
        p_plus[idx] += eps;
        write_var(&p_plus);
        let lp = no_grad(&mut eval_loss);

        let mut p_minus = orig.clone();
        p_minus[idx] -= eps;
        write_var(&p_minus);
        let lm = no_grad(&mut eval_loss);

        fd.push((lp - lm) / (2.0 * eps));
    }
    write_var(&orig);
    let cos = cosine(&analytic, &fd);
    assert!(
        cos >= 0.999,
        "{label}: finite-diff cosine={cos:.6} < 0.999 (analytic={analytic:?}, fd={fd:?})"
    );
}

fn check_param_fd<B: PrimBackend + TrainBackend, F>(
    label: &str,
    dev: &Device<B>,
    param: &Parameter<B>,
    sample_indices: &[usize],
    eps: f32,
    eval_loss: F,
) where
    F: FnMut() -> f32,
{
    check_var_fd(label, dev, &param.var(), sample_indices, eps, eval_loss);
}

#[allow(clippy::too_many_lines)]
fn run_phase5_models_suite<B: PrimBackend + TrainBackend>(dev: &Device<B>, tag: &str) {
    let ids = Tensor::from_slice_i32(dev, &[1, 3, 2, 4, 0], [1, 5]).unwrap();
    let targets = Tensor::from_slice_i32(dev, &[3, 2, 4, 0, 1], [1, 5]).unwrap();
    let eps = 5e-3_f32;

    // ============================================================================================
    // 1. Gemma 4: Sliding(hd=8) + Global(hd=512, partial_rotary=0.25, k_eq_v) + KV-Sharing Consumer
    //    (double_wide_mlp) + PLE + final_logit_softcapping=30.0
    // ============================================================================================
    {
        let cfg = Gemma4TrainConfig {
            vocab_size: 8,
            hidden_size: 16,
            intermediate_size: 12,
            num_attention_heads: 2,
            layer_specs: vec![
                // Layer 0: SlidingWindow producer
                LayerAttnSpec {
                    kind: LayerAttnKind::SlidingWindow { window_size: 3 },
                    head_dim: 8,
                    num_kv_heads: 1,
                    rope_theta: 10_000.0,
                    partial_rotary_factor: 1.0,
                    kv_source_layer: None,
                    k_eq_v: false,
                    double_wide_mlp: false,
                },
                // Layer 1: FullGlobal producer with head_dim=512, partial RoPE 0.25, k_eq_v=true!
                LayerAttnSpec {
                    kind: LayerAttnKind::FullGlobal,
                    head_dim: 512,
                    num_kv_heads: 1,
                    rope_theta: 1_000_000.0,
                    partial_rotary_factor: 0.25,
                    kv_source_layer: None,
                    k_eq_v: true,
                    double_wide_mlp: false,
                },
                // Layer 2: SlidingWindow KV-sharing consumer of Layer 0 + double_wide_mlp
                LayerAttnSpec {
                    kind: LayerAttnKind::SlidingWindow { window_size: 3 },
                    head_dim: 8,
                    num_kv_heads: 1,
                    rope_theta: 10_000.0,
                    partial_rotary_factor: 1.0,
                    kv_source_layer: Some(0),
                    k_eq_v: false,
                    double_wide_mlp: true,
                },
                // Layer 3: FullGlobal KV-sharing consumer of Layer 1 (head_dim=512, k_eq_v
                // fan-in!)
                LayerAttnSpec {
                    kind: LayerAttnKind::FullGlobal,
                    head_dim: 512,
                    num_kv_heads: 1,
                    rope_theta: 1_000_000.0,
                    partial_rotary_factor: 0.25,
                    kv_source_layer: Some(1),
                    k_eq_v: true,
                    double_wide_mlp: false,
                },
            ],
            rms_norm_eps: 1e-6,
            final_logit_softcapping: Some(30.0),
            hidden_size_per_layer_input: 6,
            vocab_size_per_layer_input: 8,
        };
        let model = Gemma4TrainModel::new(dev, cfg).expect("gemma4 model");
        assert_eq!(model.family(), BackboneFamily::Gemma4);
        // Verify KV-sharing consumer layers own no k_proj / v_proj
        assert!(model.layers[2].k_proj.is_none());
        assert!(model.layers[3].k_proj.is_none());
        // Verify k_eq_v producer owns k_proj but no v_proj
        assert!(model.layers[1].k_proj.is_some());
        assert!(model.layers[1].v_proj.is_none());

        let loss = TrainableBackbone::forward_loss(&model, &ids, &targets).expect("g4 loss");
        loss.backward().expect("g4 bwd");
        let params = model.named_parameters();
        let eval_g4 = || {
            model
                .forward_loss(&ids, &targets)
                .unwrap()
                .data()
                .to_vec_f32()
                .unwrap()[0]
        };
        // Check producer Layer 0 k_proj (KV-sharing fan-in from Layer 0 + Layer 2)
        check_param_fd(
            &format!("{tag}:gemma4:L0.k_proj(kv_fanin)"),
            dev,
            &params["layers.0.k_proj.weight"],
            &[0, 5, 11, 23, 47],
            eps,
            eval_g4,
        );
        // Check producer Layer 1 k_proj (head_dim=512 + k_eq_v + KV-sharing fan-in from Layer 1 +
        // Layer 3!)
        check_param_fd(
            &format!("{tag}:gemma4:L1.k_proj(hd512+k_eq_v+fanin)"),
            dev,
            &params["layers.1.k_proj.weight"],
            &[0, 17, 130, 511, 1025],
            eps,
            eval_g4,
        );
        // Check PLE embedding backward
        check_param_fd(
            &format!("{tag}:gemma4:ple_embed"),
            dev,
            &params["ple_embed.weight"],
            &[24, 25, 30, 48, 72],
            eps,
            eval_g4,
        );
        // Check double-wide MLP gate_proj in Layer 2
        check_param_fd(
            &format!("{tag}:gemma4:L2.gate_proj(double_wide)"),
            dev,
            &params["layers.2.gate_proj.weight"],
            &[0, 13, 29, 100, 200],
            eps,
            eval_g4,
        );
    }

    // ============================================================================================
    // 2. Gemma 4 VisionTower (2D Axial RoPE + ClippedLinear + SpatialAvgPool + PolicyLinear)
    // ============================================================================================
    {
        let vcfg = Gemma4VisionTrainConfig {
            patch_dim: 6,
            hidden_size: 8,
            num_heads: 2,
            intermediate_size: 12,
            num_layers: 1,
            spatial_pool: 2,
            llm_hidden_size: 10,
            clip_bound: 1.5,
            rope_theta: 100.0,
        };
        let tower = Gemma4VisionTrainTower::new(
            dev,
            vcfg,
            SubmodulePolicy::Full,
            SubmodulePolicy::Lora,
            2,
            4.0,
        )
        .expect("g4 vision");
        let patches = Variable::param(
            Tensor::from_slice_f32(
                dev,
                &(0..24)
                    .map(|i| ((i as f32) * 0.17).sin() * 0.6)
                    .collect::<Vec<_>>(),
                [1, 4, 6],
            )
            .unwrap(),
        );
        let px = Tensor::from_slice_f32(dev, &[0.0, 1.0, 0.0, 1.0], [4]).unwrap();
        let py = Tensor::from_slice_f32(dev, &[0.0, 0.0, 1.0, 1.0], [4]).unwrap();
        let proj_w = Variable::constant(
            Tensor::from_slice_f32(
                dev,
                &(0..20)
                    .map(|i| ((i as f32) * 0.31).cos() * 0.5)
                    .collect::<Vec<_>>(),
                [1, 2, 10],
            )
            .unwrap(),
        );
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let out = tower.forward(&patches, &px, &py).expect("g4 vision fwd");
            assert_eq!(out.dims(), [1, 2, 10]);
            out.mul(&proj_w)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            audit.assert_zero_syncs().unwrap();
        }
        let params: std::collections::BTreeMap<_, _> = tower
            .trainable_params()
            .into_iter()
            .map(|p| (p.name, p.var))
            .collect();
        let eval_v = || {
            tower
                .forward(&patches, &px, &py)
                .unwrap()
                .mul(&proj_w)
                .unwrap()
                .sum_all()
                .unwrap()
                .data()
                .to_vec_f32()
                .unwrap()[0]
        };
        check_var_fd(
            &format!("{tag}:gemma4_vit:q_proj"),
            dev,
            &params["vision.blocks.0.q_proj.weight"],
            &[0, 3, 9, 17, 33],
            eps,
            eval_v,
        );
        check_var_fd(
            &format!("{tag}:gemma4_vit:projector_lora_b"),
            dev,
            &params["vision.projector.lora_b"],
            &[0, 1, 5, 11, 17],
            eps,
            eval_v,
        );
    }

    // ============================================================================================
    // 3. Nemotron-H Hybrid ("ME*-": Mamba-2 SSD + ReLU² Grouped-MoE + NoPE GQA + Dense MLP)
    // ============================================================================================
    {
        let ncfg = NemotronTrainConfig {
            vocab_size: 8,
            hidden_size: 8,
            hybrid_override_pattern: "ME*-".to_owned(),
            mamba_num_heads: 2,
            mamba_head_dim: 4,
            mamba_n_groups: 2,
            ssm_state_size: 2,
            conv_kernel: 4,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            intermediate_size: 12,
            num_experts: 4,
            top_k: 2,
            moe_intermediate_size: 6,
            aux_loss_coef: 0.02,
            z_loss_coef: 0.01,
            rms_norm_eps: 1e-5,
        };
        let model = NemotronTrainModel::new(dev, ncfg).expect("nemotron model");
        assert_eq!(model.family(), BackboneFamily::NemotronH);
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let loss = TrainableBackbone::forward_loss(&model, &ids, &targets).expect("nem loss");
            loss.backward().expect("nem bwd");
            audit.assert_zero_syncs().unwrap();
        }
        let params = model.named_parameters();
        let eval_nem = || {
            model
                .forward_loss(&ids, &targets)
                .unwrap()
                .data()
                .to_vec_f32()
                .unwrap()[0]
        };
        check_param_fd(
            &format!("{tag}:nemotron:L0.mamba.conv_w"),
            dev,
            &params["layers.0.conv_w"],
            &[0, 3, 7, 15, 22],
            eps,
            eval_nem,
        );
        check_param_fd(
            &format!("{tag}:nemotron:L0.mamba.a_log"),
            dev,
            &params["layers.0.a_log"],
            &[0, 1, 2, 3],
            eps,
            eval_nem,
        );
        check_param_fd(
            &format!("{tag}:nemotron:L1.moe.w_up"),
            dev,
            &params["layers.1.w_up"],
            &[0, 5, 19, 48, 97],
            eps,
            eval_nem,
        );
        check_param_fd(
            &format!("{tag}:nemotron:L2.nope_attn.q_proj"),
            dev,
            &params["layers.2.q_proj.weight"],
            &[0, 4, 11, 27, 45],
            eps,
            eval_nem,
        );
        check_param_fd(
            &format!("{tag}:nemotron:L3.mlp.up_proj"),
            dev,
            &params["layers.3.up_proj.weight"],
            &[0, 6, 17, 33, 71],
            eps,
            eval_nem,
        );
    }

    // ============================================================================================
    // 4. Qwen4 (Hyper-Connections + Gated DeltaNet + QSA Sparse Attn + SwiGLU MoE + ViT)
    // ============================================================================================
    {
        let qcfg = Qwen4TrainConfig {
            vocab_size: 8,
            hidden_size: 8,
            hc_streams: 4,
            layer_kinds: vec![Qwen4LayerKind::Gdn, Qwen4LayerKind::Qsa],
            gdn_hk: 2,
            gdn_hv: 4,
            gdn_dk: 4,
            gdn_dv: 2,
            qsa_hq: 2,
            qsa_hkv: 1,
            qsa_head_dim: 4,
            qsa_block_size: 2,
            qsa_top_b: 2,
            num_experts: 4,
            top_k: 2,
            moe_intermediate_size: 6,
            aux_loss_coef: 0.02,
            z_loss_coef: 0.01,
            rms_norm_eps: 1e-6,
        };
        let model = Qwen4TrainModel::new(dev, qcfg).expect("qwen4 model");
        assert_eq!(model.family(), BackboneFamily::Qwen4);
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let loss = TrainableBackbone::forward_loss(&model, &ids, &targets).expect("q4 loss");
            loss.backward().expect("q4 bwd");
            audit.assert_zero_syncs().unwrap();
        }
        let params = model.named_parameters();
        let eval_q4 = || {
            model
                .forward_loss(&ids, &targets)
                .unwrap()
                .data()
                .to_vec_f32()
                .unwrap()[0]
        };
        check_param_fd(
            &format!("{tag}:qwen4:L0.gdn.q_proj"),
            dev,
            &params["layers.0.gdn.q_proj.weight"],
            &[0, 3, 9, 17, 31],
            eps,
            eval_q4,
        );
        // Note: at Layer 0 sublayer 1 all HC streams are identical copies of `emb`, so
        // softmax-normalized `alpha1` has mathematically zero gradient; verify `hc_alpha2`
        // (after non-uniform `beta1` branch injection breaks stream symmetry).
        check_param_fd(
            &format!("{tag}:qwen4:L0.hc_alpha2"),
            dev,
            &params["layers.0.hc_alpha2.weight"],
            &[0, 5, 13, 27, 55],
            1e-2,
            eval_q4,
        );
        check_param_fd(
            &format!("{tag}:qwen4:L1.qsa.q_proj"),
            dev,
            &params["layers.1.qsa.q_proj.weight"],
            &[0, 2, 11, 21, 41],
            eps,
            eval_q4,
        );
        check_param_fd(
            &format!("{tag}:qwen4:L1.moe.w_gate"),
            dev,
            &params["layers.1.w_gate"],
            &[0, 7, 23, 51, 95],
            eps,
            eval_q4,
        );

        // Qwen4 ViT (2D M-RoPE + Spatial Merger)
        let vit_cfg = Qwen4VisionTrainConfig {
            patch_dim: 6,
            hidden_size: 8,
            num_heads: 2,
            intermediate_size: 10,
            num_layers: 1,
            spatial_merge: 4,
            llm_hidden_size: 8,
            rope_theta: 10_000.0,
        };
        let vit = Qwen4VisionTrainTower::new(
            dev,
            vit_cfg,
            SubmodulePolicy::Full,
            SubmodulePolicy::Full,
            4,
            8.0,
        )
        .expect("q4 vit");
        let patches = Variable::param(
            Tensor::from_slice_f32(
                dev,
                &(0..24)
                    .map(|i| ((i as f32) * 0.21).cos() * 0.5)
                    .collect::<Vec<_>>(),
                [1, 4, 6],
            )
            .unwrap(),
        );
        let px = Tensor::from_slice_f32(dev, &[0.0, 1.0, 0.0, 1.0], [4]).unwrap();
        let py = Tensor::from_slice_f32(dev, &[0.0, 0.0, 1.0, 1.0], [4]).unwrap();
        let w_out = Variable::constant(
            Tensor::from_slice_f32(
                dev,
                &[0.4, -0.3, 0.5, -0.2, 0.6, -0.4, 0.3, -0.5],
                [1, 1, 8],
            )
            .unwrap(),
        );
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let out = vit.forward(&patches, &px, &py).expect("q4 vit fwd");
            assert_eq!(out.dims(), [1, 1, 8]);
            out.mul(&w_out)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            audit.assert_zero_syncs().unwrap();
        }
        let vp: std::collections::BTreeMap<_, _> = vit
            .trainable_params()
            .into_iter()
            .map(|p| (p.name, p.var))
            .collect();
        let eval_vit = || {
            vit.forward(&patches, &px, &py)
                .unwrap()
                .mul(&w_out)
                .unwrap()
                .sum_all()
                .unwrap()
                .data()
                .to_vec_f32()
                .unwrap()[0]
        };
        check_var_fd(
            &format!("{tag}:qwen4_vit:merger_fc2"),
            dev,
            &vp["qwen4_vit.merger_fc2.weight"],
            &[0, 5, 19, 37, 88],
            eps,
            eval_vit,
        );
    }
}

#[test]
fn test_backbone_registry_all_11_families_and_gemma4_config_parsing() {
    assert_eq!(BackboneRegistry::registered_families().len(), 11);
    for mt in [
        "qwen2",
        "qwen3",
        "llama",
        "smollm",
        "mistral",
        "mixtral",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma4",
        "nemotron_h",
        "qwen4",
        "qwen3_asr",
    ] {
        let (fam, caps) = BackboneRegistry::resolve(mt).expect("registered family");
        if fam == BackboneFamily::Gemma4 {
            assert_eq!(caps.max_head_dim, 512);
            assert!(caps.supports_kv_sharing);
            assert!(caps.supports_softcap);
        }
        if fam == BackboneFamily::NemotronH {
            assert!(caps.supports_ssm);
            assert!(caps.supports_moe);
        }
        if fam == BackboneFamily::Qwen4 {
            assert!(caps.supports_gdn);
            assert!(caps.supports_moe);
            assert!(caps.supports_multimodal);
        }
    }

    // Gemma 4 config.json parsing with head_dim=512, KV sharing, k_eq_v, double-wide MLP, softcap
    let g4_json = r#"{
        "model_type": "gemma4",
        "bos_token_id": 2,
        "eos_token_id": [1, 106],
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 12,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "sliding_window": 512,
            "attention_k_eq_v": true,
            "num_kv_shared_layers": 4,
            "use_double_wide_mlp": true,
            "final_logit_softcapping": 30.0,
            "hidden_activation": "gelu_pytorch_tanh",
            "vocab_size": 262144
        }
    }"#;
    let cfg = CausalLmConfig::from_json_str(g4_json).expect("parse gemma4");
    assert_eq!(cfg.family, CausalLmFamily::Gemma4);
    assert_eq!(cfg.final_logit_softcapping, Some(30.0));
    assert_eq!(cfg.layer_specs.len(), 12);
    // Layer 5 is full global (head_dim=512, k_eq_v=true, partial_rotary=0.25)
    assert_eq!(cfg.layer_specs[5].kind, LayerAttnKind::FullGlobal);
    assert_eq!(cfg.layer_specs[5].head_dim, 512);
    assert!(cfg.layer_specs[5].k_eq_v);
    assert_eq!(cfg.layer_specs[5].kv_source_layer, None);
    // Layer 11 is trailing shared full global layer -> shares KV from Layer 5 &
    // double_wide_mlp=true
    assert_eq!(cfg.layer_specs[11].kind, LayerAttnKind::FullGlobal);
    assert_eq!(cfg.layer_specs[11].kv_source_layer, Some(5));
    assert!(cfg.layer_specs[11].double_wide_mlp);
}

#[test]
fn test_cpu_phase5_gemma4_nemotron_qwen4_gradcheck() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    run_phase5_models_suite(&dev, "cpu");
    assert_eq!(dev.allocator().stats().live_bytes, 0);
}

#[cfg(target_os = "macos")]
#[test]
fn test_metal_phase5_gemma4_nemotron_qwen4_gradcheck() {
    let dev =
        Device::new(Arc::new(tensa_metal::MetalContext::new().expect("metal"))).expect("metal dev");
    run_phase5_models_suite(&dev, "metal");
    dev.flush().expect("flush");
    assert_eq!(dev.allocator().stats().live_bytes, 0);
}
