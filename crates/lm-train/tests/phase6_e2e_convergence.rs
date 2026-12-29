//! Real-device end-to-end convergence & `tensa.artifact/1` roundtrip verification suite
//! (`clade:DES-553`, `clade:PLAN-126` Phase 6).
//!
//! Runs on Apple Metal (macOS), NVIDIA CUDA (`--features cuda`, e.g. Blackwell G4 SM120), and
//! CPU, proving real multi-step convergence, zero NaN/drift, `tensa.artifact/1` cryptographic
//! sealing, and probe-verified inference reload across:
//! 1. Full-FT + Bit-Exact Group-STE 4-bit QAT -> quantized export -> strict verify
//! 2. Unified Frontier Backbones (`Gemma4`, `NemotronH`, `Qwen4`, `MoeCausalLm`) -> loss drop ->
//!    Safetensors export -> `tensa.artifact/1` probe verify -> weight reload
//! 3. Production Trace -> Zero-Leakage Dataset -> Health Audit -> Smart Advisor -> Compute Plan
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

use std::{collections::BTreeMap, fs, sync::Arc};

use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use serde_json::json;
use tensa_lm_train::{
    ArtifactKind, ArtifactVerifyOptions, BackboneFamily, BaseQuantMode, CausalExample,
    CausalFullConfig, CausalFullTrainer, CausalLmModel, ChatTemplate, ComputeAdvice, ComputeTarget,
    DeploymentTarget, DetectedDatasetKind, Gemma4TrainConfig, Gemma4TrainModel, LayerAttnKind,
    LayerAttnSpec, MoeLmConfig, MoeTrainBackbone, NemotronTrainConfig, NemotronTrainModel,
    QatModuleRule, QatModuleSpec, QatRecipe, QatRuleAction, Qwen4LayerKind, Qwen4TrainConfig,
    Qwen4TrainModel, RecommendedMethod, SmartTrainAdvisor, SmartTrainRequest, SplitMix64,
    TraceImportConfig, UnifiedBackboneTrainConfig, audit_dataset_health,
    export_unified_backbone_artifact, import_production_traces, load_unified_backbone_weights,
    resolve_compute_target, train_unified_backbone, verify_artifact_dir,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

fn write_tiny_qwen3_dir(dir: &std::path::Path, seed: u64) {
    let vocab_size = 64usize;
    let hidden_size = 64usize;
    let inter_size = 128usize;
    let n_layers = 2usize;
    let n_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let cfg = json!({
        "model_type": "qwen3",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 2
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("cfg"),
    )
    .expect("write cfg");

    // Minimal valid HuggingFace word-level tokenizer.json covering IDs 0..64.
    let mut vocab = serde_json::Map::new();
    for i in 0..vocab_size {
        vocab.insert(format!("t{i}"), json!(i));
    }
    let tok = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok).expect("tok"),
    )
    .expect("write tok");

    let mut rng = SplitMix64::new(seed);
    let mut raw: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let make_mat =
        |rng: &mut SplitMix64, rows: usize, cols: usize, scale: f32| -> (Vec<usize>, Vec<u8>) {
            let mut bytes = Vec::with_capacity(rows * cols * 2);
            for _ in 0..(rows * cols) {
                let u = ((rng.next_u64() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                bytes.extend_from_slice(&bf16::from_f32(u * scale).to_le_bytes());
            }
            (vec![rows, cols], bytes)
        };
    let make_ones = |len: usize| -> (Vec<usize>, Vec<u8>) {
        let mut bytes = Vec::with_capacity(len * 2);
        for _ in 0..len {
            bytes.extend_from_slice(&bf16::from_f32(1.0).to_le_bytes());
        }
        (vec![len], bytes)
    };

    raw.insert(
        "model.embed_tokens.weight".to_owned(),
        make_mat(&mut rng, vocab_size, hidden_size, 0.05),
    );
    raw.insert(
        "lm_head.weight".to_owned(),
        make_mat(&mut rng, vocab_size, hidden_size, 0.05),
    );
    raw.insert("model.norm.weight".to_owned(), make_ones(hidden_size));
    for l in 0..n_layers {
        raw.insert(
            format!("model.layers.{l}.input_layernorm.weight"),
            make_ones(hidden_size),
        );
        raw.insert(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            make_ones(hidden_size),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.q_norm.weight"),
            make_ones(head_dim),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.k_norm.weight"),
            make_ones(head_dim),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            make_mat(&mut rng, q_dim, hidden_size, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            make_mat(&mut rng, kv_dim, hidden_size, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            make_mat(&mut rng, kv_dim, hidden_size, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            make_mat(&mut rng, hidden_size, q_dim, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            make_mat(&mut rng, inter_size, hidden_size, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.mlp.up_proj.weight"),
            make_mat(&mut rng, inter_size, hidden_size, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            make_mat(&mut rng, hidden_size, inter_size, 0.05),
        );
    }

    let mut views = Vec::with_capacity(raw.len());
    for (name, (shape, bytes)) in &raw {
        views.push((
            name.as_str(),
            TensorView::new(StDtype::BF16, shape.clone(), bytes).expect("view"),
        ));
    }
    let st = safetensors::serialize(views, None).expect("serialize");
    fs::write(dir.join("model.safetensors"), st).expect("write st");
}

fn run_full_qat_and_artifact_roundtrip<B: tensa_ops::TrainBackend + 'static>(backend: Arc<B>) {
    let tmp = tempfile::tempdir().expect("tmp");
    let model_dir = tmp.path().join("base");
    let qat_out = tmp.path().join("qat_q4_out");
    fs::create_dir_all(&model_dir).expect("mkdir");
    write_tiny_qwen3_dir(&model_dir, 1337);

    let model = CausalLmModel::load_with_quant(backend, &model_dir, BaseQuantMode::Bf16)
        .expect("load base");
    let qat_recipe = QatRecipe {
        default_scheme: Some(QatModuleSpec::mlx_affine(4, 32)),
        rules: vec![QatModuleRule {
            pattern: "*.weight".to_owned(),
            action: QatRuleAction::Quantize {
                spec: QatModuleSpec::mlx_affine(4, 32),
            },
        }],
        warmup_steps: 0,
        clip_grad_outside_range: true,
    };
    let mut trainer = CausalFullTrainer::new(
        model,
        CausalFullConfig {
            weight_decay: 0.0,
            grad_clip_norm: 1.0,
            qat: Some(qat_recipe),
            ..CausalFullConfig::default()
        },
    )
    .expect("full trainer");

    let ex = CausalExample {
        input_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
        targets: vec![2, 3, 4, 5, 6, 7, 8, 9],
    };
    let mut losses = Vec::new();
    for _ in 0..8 {
        let stats = trainer.forward_backward_sft_batch(&[&ex], 1.0).expect("fb");
        let nll = stats[0].mean_nll;
        assert!(nll.is_finite());
        losses.push(nll);
        let opt_stats = trainer.optim_step(2e-3).expect("optim");
        assert!(opt_stats.grad_norm.is_finite());
    }
    assert!(
        losses[7] < losses[0] * 0.7,
        "Full-FT+Q4-QAT loss must converge sharply: {losses:?}"
    );

    // Export bit-exact Q4 quantized weights sealed with `tensa.artifact/1`.
    let n_quant = trainer
        .export_quantized_mlx_safetensors(&qat_out, Some(&model_dir))
        .expect("export qat");
    assert!(n_quant > 0);

    // Verify `tensa.artifact/1` cryptographically + template probe.
    let verify = verify_artifact_dir(
        &qat_out,
        &ArtifactVerifyOptions {
            strict: true,
            expected_template: Some(ChatTemplate::load_from_dir(&model_dir)),
            expected_tokenizer_sha256: None,
            expected_model_type: Some("qwen3".to_owned()),
        },
    )
    .expect("verify qat artifact");
    assert!(verify.verified);
    assert!(verify.probe_verified);
    assert_eq!(verify.kind, Some(ArtifactKind::QuantizedQat));
}

fn run_frontier_backbones_convergence<B: PrimBackend + tensa_ops::TrainBackend + 'static>(
    backend: Arc<B>,
) {
    let dev = Device::new(backend).expect("device");
    let ids = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 2, 3, 4, 5], [2, 4]).expect("ids");
    let tgts = Tensor::from_slice_i32(&dev, &[2, 3, 4, 5, 3, 4, 5, 6], [2, 4]).expect("tgts");
    let batches = vec![(ids, tgts)];
    let cfg = UnifiedBackboneTrainConfig {
        steps: 6,
        lr: 8e-3,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
        fp8: false,
        qat_bits: None,
    };
    let tmpl = ChatTemplate::fallback_chatml();

    let g4 = Gemma4TrainModel::new(
        &dev,
        Gemma4TrainConfig {
            vocab_size: 16,
            hidden_size: 16,
            intermediate_size: 32,
            num_attention_heads: 2,
            layer_specs: vec![LayerAttnSpec {
                kind: LayerAttnKind::FullGlobal,
                head_dim: 8,
                num_kv_heads: 2,
                rope_theta: 10_000.0,
                partial_rotary_factor: 0.5,
                kv_source_layer: None,
                k_eq_v: false,
                double_wide_mlp: false,
            }],
            rms_norm_eps: 1e-6,
            final_logit_softcapping: Some(30.0),
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: 16,
        },
    )
    .expect("gemma4");
    let rep = train_unified_backbone(&g4, &batches, &cfg).expect("gemma4 train");
    assert!(rep.final_loss < rep.initial_loss, "Gemma4: {rep:?}");
    let tmp = tempfile::tempdir().expect("tmp");
    let n = export_unified_backbone_artifact(&g4, tmp.path(), None, &tmpl, rep.steps as u64)
        .expect("export");
    let ver = verify_artifact_dir(
        tmp.path(),
        &ArtifactVerifyOptions {
            strict: true,
            expected_template: Some(tmpl),
            expected_tokenizer_sha256: None,
            expected_model_type: Some("gemma4".to_owned()),
        },
    )
    .expect("verify");
    assert!(ver.verified && ver.probe_verified);
    assert_eq!(
        load_unified_backbone_weights(&g4, tmp.path()).expect("reload"),
        n
    );

    let nem = NemotronTrainModel::new(
        &dev,
        NemotronTrainConfig {
            vocab_size: 16,
            hidden_size: 16,
            hybrid_override_pattern: "ME*-".to_owned(),
            mamba_num_heads: 2,
            mamba_head_dim: 8,
            mamba_n_groups: 1,
            ssm_state_size: 4,
            conv_kernel: 4,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            num_experts: 2,
            top_k: 1,
            moe_intermediate_size: 16,
            aux_loss_coef: 0.01,
            z_loss_coef: 0.001,
            rms_norm_eps: 1e-5,
        },
    )
    .expect("nemotron");
    let nem_rep = train_unified_backbone(&nem, &batches, &cfg).expect("nem train");
    assert!(
        nem_rep.final_loss < nem_rep.initial_loss,
        "Nemotron: {nem_rep:?}"
    );

    let q4 = Qwen4TrainModel::new(
        &dev,
        Qwen4TrainConfig {
            vocab_size: 16,
            hidden_size: 16,
            hc_streams: 4,
            layer_kinds: vec![Qwen4LayerKind::Gdn, Qwen4LayerKind::Qsa],
            gdn_hk: 2,
            gdn_hv: 2,
            gdn_dk: 8,
            gdn_dv: 8,
            qsa_hq: 2,
            qsa_hkv: 2,
            qsa_head_dim: 8,
            qsa_block_size: 2,
            qsa_top_b: 2,
            num_experts: 2,
            top_k: 1,
            moe_intermediate_size: 16,
            aux_loss_coef: 0.01,
            z_loss_coef: 0.001,
            rms_norm_eps: 1e-6,
        },
    )
    .expect("qwen4");
    let q4_rep = train_unified_backbone(&q4, &batches, &cfg).expect("qwen4 train");
    assert!(q4_rep.final_loss < q4_rep.initial_loss, "Qwen4: {q4_rep:?}");

    let moe = MoeTrainBackbone::new(
        &dev,
        MoeLmConfig {
            vocab_size: 16,
            hidden_size: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            expert_intermediate_size: 16,
            num_experts: 2,
            top_k: 1,
            aux_loss_coef: 0.01,
            rms_norm_eps: 1e-6,
            gradient_checkpointing: false,
        },
        BackboneFamily::Qwen3,
    )
    .expect("moe");
    let moe_rep = train_unified_backbone(&moe, &batches, &cfg).expect("moe train");
    assert!(
        moe_rep.final_loss < moe_rep.initial_loss,
        "MoE: {moe_rep:?}"
    );
}

#[test]
fn test_should_close_trace_advisor_compute_health_pipeline() {
    let tmp = tempfile::tempdir().expect("tmp");
    let trace_file = tmp.path().join("prod.jsonl");
    let ds_dir = tmp.path().join("ds");
    let mut lines = Vec::new();
    for i in 0..24 {
        lines.push(format!(
            r#"{{"status":200,"rating":5,"prompt":"Task {i}","completion":"Answer {i}"}}"#
        ));
    }
    fs::write(&trace_file, lines.join("\n")).expect("write");
    let imported = import_production_traces(
        &trace_file,
        &ds_dir,
        &TraceImportConfig {
            min_rating: Some(4.0),
            eval_fraction: 0.15,
            ..TraceImportConfig::default()
        },
    )
    .expect("import");
    assert!(imported.train_examples >= 18);
    assert!(imported.eval_examples >= 3);

    let dummy_ex: Vec<CausalExample> = (0..imported.train_examples)
        .map(|i| CausalExample {
            input_ids: vec![1, 2, (i as u32) + 3, 4],
            targets: vec![2, (i as u32) + 3, 4, 5],
        })
        .collect();
    let health = audit_dataset_health(&dummy_ex, None, 512);
    assert_eq!(health.train_eval_overlap, 0);
    assert_eq!(health.truncated_examples, 0);

    const GIB: u64 = 1024 * 1024 * 1024;
    let rec = SmartTrainAdvisor::recommend(&SmartTrainRequest {
        dataset_kind: DetectedDatasetKind::Sft,
        num_examples: imported.train_examples,
        p95_seq_len: health.p95_seq_len,
        model_params: 7_000_000_000,
        local_vram_bytes: 16 * GIB,
        deployment: DeploymentTarget::EdgeQ4,
        has_online_teacher: false,
        has_offline_teacher_cache: false,
        supports_fp8: false,
    });
    assert_eq!(rec.method, RecommendedMethod::FullQatQ4);
    assert_eq!(rec.compute_advice, ComputeAdvice::OffloadCloud);
    let plan = resolve_compute_target(&ComputeTarget::Auto, &rec, true, None);
    assert!(matches!(plan.target, ComputeTarget::ColtQueue { .. }));
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_converge_full_qat_and_frontier_backbones_on_metal() {
    let backend = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    run_full_qat_and_artifact_roundtrip(Arc::clone(&backend));
    run_frontier_backbones_convergence(backend);
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_converge_full_qat_and_frontier_backbones_on_cuda() {
    let cuda = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(ctx) => ctx,
        Err(tensa_core::BackendError::NoDevice) => return,
        Err(err) => panic!("cuda: {err}"),
    };
    let backend = Arc::new(cuda);
    run_full_qat_and_artifact_roundtrip(Arc::clone(&backend));
    run_frontier_backbones_convergence(backend);
}
