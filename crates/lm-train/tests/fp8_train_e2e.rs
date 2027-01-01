//! Comprehensive E2E verification suite for Wave 6 Track 2 — Native Delayed-Scaling FP8 Tensor
//! Core Training (`E4M3` fwd × `E5M2 × E4M3` bwd, zero-D2H `update_delayed_scale_f32`, and
//! graceful SM80/Metal/CPU fallback) wired end-to-end into `tensa-lm-train`.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::too_many_lines
)]

mod common;

use std::sync::Arc;

use common::{
    build_synthetic_lm, cosine_sim_f32, make_causal_example, max_full_weight_snapshot_diff,
    synthetic_lm_cfg,
};
use half::bf16;
use tensa_core::DeviceKind;
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    BlockPrecisionMode, CausalExample, CausalFullConfig, CausalFullTrainer, CausalLmFamily,
    CausalLoraConfig, CausalLoraTrainer, CheckpointingMode, Fp8ProjKind, Fp8TrainConfig,
    Fp8TrainPath, PrecisionSpecV2, QatModuleSpec, QatRecipe, QatSchemeConfig, TrainRecipeConfig,
    TrainRecipeV2,
};
use tensa_ops::TrainBackend;

// ===========================================================================
// 1. Config & YAML/JSON Deserialization, Backward Compat & Validation Tests
// ===========================================================================

#[test]
fn test_fp8_config_yaml_backward_compat_validation_and_first_last_guard() {
    // Default off everywhere (100% backward compatible).
    assert!(!Fp8TrainConfig::default().enabled);
    assert!(Fp8TrainConfig::default().first_last_bf16);
    assert_eq!(Fp8TrainConfig::default().amax_history_len, 16);
    assert!(!CausalFullConfig::default().fp8.enabled);
    assert!(!CausalLoraConfig::default().fp8.enabled);
    assert!(!TrainRecipeConfig::default().fp8);
    assert!(
        !TrainRecipeV2::default()
            .precision
            .resolve_fp8_config()
            .expect("default v2 precision")
            .enabled
    );

    let tmp = tempfile::tempdir().expect("tempdir");

    // Existing v1 YAML without `fp8:` parses unchanged and migrates with FP8 disabled.
    let legacy_v1 = tmp.path().join("legacy_v1.yaml");
    std::fs::write(&legacy_v1, TrainRecipeConfig::sample_yaml()).expect("write v1");
    let parsed_v1 = TrainRecipeConfig::from_file(&legacy_v1).expect("parse v1");
    assert!(!parsed_v1.fp8);
    assert!(!parsed_v1.resolved_fp8_config().expect("v1 fp8").enabled);
    let migrated_v1 = TrainRecipeV2::load_from_path(&legacy_v1).expect("migrate v1");
    assert_eq!(migrated_v1.precision.dtype, "bf16");
    assert!(
        !migrated_v1
            .precision
            .resolve_fp8_config()
            .expect("migrated v1 fp8")
            .enabled
    );

    // v1 YAML with `fp8: true` + `fp8_config` silently migrates to v2 with FP8 enabled.
    let v1_fp8 = tmp.path().join("v1_fp8.yaml");
    std::fs::write(
        &v1_fp8,
        r#"
mode: sft
model: qwen3-1.7b
data: train.jsonl
fp8: true
fp8_config:
  amax_history_len: 32
  margin: 1
  max_nan_strikes: 4
  first_last_bf16: true
"#,
    )
    .expect("write v1 fp8");
    let v1_migrated = TrainRecipeV2::load_from_path(&v1_fp8).expect("migrate v1 fp8");
    assert_eq!(v1_migrated.precision.dtype, "fp8");
    let resolved_v1 = v1_migrated
        .precision
        .resolve_fp8_config()
        .expect("resolved v1");
    assert!(resolved_v1.enabled);
    assert_eq!(resolved_v1.amax_history_len, 32);
    assert_eq!(resolved_v1.margin, 1);
    assert_eq!(resolved_v1.max_nan_strikes, 4);
    assert!(resolved_v1.first_last_bf16);

    // Native v2 YAML with `precision.dtype: fp8` and custom `fp8AmaxHistory`.
    let v2_fp8 = tmp.path().join("v2_fp8.yaml");
    std::fs::write(
        &v2_fp8,
        r#"
schemaVersion: 2
method: full_ft
model:
  path: qwen3-1.7b
  quant: bf16
precision:
  dtype: fp8
  fp8AmaxHistory: 24
data:
  trainPath: train.jsonl
train:
  out: ./out_fp8
"#,
    )
    .expect("write v2 fp8");
    let loaded_v2 = TrainRecipeV2::load_from_path(&v2_fp8).expect("load v2 fp8");
    let resolved_v2 = loaded_v2.precision.resolve_fp8_config().expect("v2 fp8");
    assert!(resolved_v2.enabled);
    assert_eq!(resolved_v2.amax_history_len, 24);
    assert!(resolved_v2.first_last_bf16);

    // Native v2 JSON with explicit nested `precision.fp8` block.
    let v2_json = tmp.path().join("v2_fp8.json");
    std::fs::write(
        &v2_json,
        serde_json::to_vec_pretty(&serde_json::json!({
            "schemaVersion": 2,
            "method": "full_ft",
            "model": { "path": "qwen3-1.7b", "quant": "bf16" },
            "precision": {
                "dtype": "fp8_e4m3",
                "fp8": {
                    "enabled": true,
                    "amaxHistoryLen": 12,
                    "margin": 2,
                    "maxNanStrikes": 5,
                    "fastAccum": true,
                    "firstLastBf16": true
                }
            },
            "data": { "trainPath": "train.jsonl" },
            "train": { "out": "./out_fp8_json" }
        }))
        .expect("json"),
    )
    .expect("write v2 json");
    let loaded_json = TrainRecipeV2::load_from_path(&v2_json).expect("load v2 json");
    let rj = loaded_json.precision.resolve_fp8_config().expect("rj");
    assert!(rj.enabled);
    assert_eq!(rj.amax_history_len, 12);
    assert_eq!(rj.margin, 2);
    assert_eq!(rj.max_nan_strikes, 5);
    assert!(rj.first_last_bf16);

    // Invalid `amax_history_len == 0` MUST be rejected across all config entry points.
    let bad_hist_fp8 = Fp8TrainConfig {
        amax_history_len: 0,
        ..Fp8TrainConfig::enabled_default()
    };
    assert!(bad_hist_fp8.validate().is_err());
    assert!(
        CausalFullConfig {
            fp8: bad_hist_fp8,
            ..CausalFullConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CausalLoraConfig {
            fp8: bad_hist_fp8,
            ..CausalLoraConfig::default()
        }
        .validate(2)
        .is_err()
    );
    assert!(
        PrecisionSpecV2 {
            dtype: "fp8".to_owned(),
            fp8_amax_history: 0,
            fp8: None,
            qat: None,
        }
        .resolve_fp8_config()
        .is_err()
    );
    let bad_yaml = tmp.path().join("bad_fp8_hist.yaml");
    std::fs::write(
        &bad_yaml,
        "schemaVersion: 2\nprecision:\n  dtype: fp8\n  fp8AmaxHistory: 0\n",
    )
    .expect("write bad yaml");
    assert!(TrainRecipeV2::load_from_path(&bad_yaml).is_err());

    // `first_last_bf16` invariant: disabling when enabled MUST be rejected.
    let bad_guard = Fp8TrainConfig {
        first_last_bf16: false,
        ..Fp8TrainConfig::enabled_default()
    };
    assert!(bad_guard.validate().is_err());
    let bad_guard_yaml = tmp.path().join("bad_first_last.yaml");
    std::fs::write(
        &bad_guard_yaml,
        "schemaVersion: 2\nprecision:\n  dtype: fp8\n  fp8:\n    enabled: true\n    \
         firstLastBf16: false\n",
    )
    .expect("write bad guard yaml");
    assert!(TrainRecipeV2::load_from_path(&bad_guard_yaml).is_err());

    // Conflicting FP8 + QAT or FP8 + MXFP8 MUST be rejected.
    let qat = QatRecipe {
        default_scheme: Some(QatModuleSpec {
            scheme: QatSchemeConfig::MlxAffine,
            bits: 4,
            group_size: 64,
        }),
        ..QatRecipe::default()
    };
    assert!(
        CausalFullConfig {
            fp8: Fp8TrainConfig::enabled_default(),
            qat: Some(qat.clone()),
            ..CausalFullConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CausalFullConfig {
            fp8: Fp8TrainConfig::enabled_default(),
            precision_mode: BlockPrecisionMode::MxFp8,
            ..CausalFullConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        PrecisionSpecV2 {
            dtype: "fp8".to_owned(),
            fp8_amax_history: 16,
            fp8: None,
            qat: Some(qat),
        }
        .resolve_fp8_config()
        .is_err()
    );

    // Explicit `should_use_fp8_for_tensor` whitelist: `embed_tokens` and `lm_head` stay BF16.
    let en = Fp8TrainConfig::enabled_default();
    assert!(!en.should_use_fp8_for_tensor("model.embed_tokens.weight"));
    assert!(!en.should_use_fp8_for_tensor("lm_head.weight"));
    assert!(!en.should_use_fp8_for_tensor("model.norm.weight"));
    assert!(!en.should_use_fp8_for_tensor("model.layers.0.input_layernorm.weight"));
    assert!(!en.should_use_fp8_for_tensor("model.layers.0.self_attn.q_proj.bias"));
    for proj in Fp8ProjKind::ALL {
        assert!(en.should_use_fp8_for_tensor(&format!("model.layers.0.{}.weight", proj.name())));
    }
}

// ===========================================================================
// 2. Shared Backend Verification Harness (CPU + Apple Metal + NVIDIA CUDA)
// ===========================================================================

fn verify_full_ft_fp8_convergence_parity_and_lifecycle<B: TrainBackend>(dev: Arc<B>, label: &str) {
    let expect_hw = dev.caps().kind == DeviceKind::Cuda
        && dev.caps().compute_capability.is_some_and(|cc| cc >= (8, 9));

    // Dimensions are multiples of 16 (`D=64, inter=128, seq=32`) so on SM89+ CUDA:
    // `m * n * k = 32 * 64 * 64 = 131,072 >= CUBLASLT_FP8_MIN_MACS (32,768)` -> REAL hardware
    // FP8 Tensor Core GEMMs execute on every single projection!
    let cfg = synthetic_lm_cfg(2, 4, 2, 16, 48);
    let model_bf16 = build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 42);
    let model_fp8 = build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 42);

    let mut bf16_tr = CausalFullTrainer::new(
        model_bf16,
        CausalFullConfig {
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            checkpointing: CheckpointingMode::Full,
            cuda_graph: true,
            ..CausalFullConfig::default()
        },
    )
    .expect("bf16 full trainer");

    let mut fp8_tr = CausalFullTrainer::new(
        model_fp8,
        CausalFullConfig {
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            checkpointing: CheckpointingMode::Full,
            cuda_graph: true,
            fp8: Fp8TrainConfig {
                amax_history_len: 8,
                margin: 0,
                max_nan_strikes: 3,
                fast_accum: true,
                first_last_bf16: true,
                enabled: true,
            },
            ..CausalFullConfig::default()
        },
    )
    .expect("fp8 full trainer");

    // Verify `first_last_bf16` invariant: ONLY `num_layers * 7` projections tracked.
    let st0 = fp8_tr.fp8_stats();
    assert!(st0.enabled);
    assert_eq!(st0.tracked_projections, cfg.num_hidden_layers * 7);
    assert_eq!(st0.hardware_fp8_supported, expect_hw);
    assert_eq!(
        st0.active_path,
        if expect_hw {
            Fp8TrainPath::HardwareTensorCore
        } else {
            Fp8TrainPath::EmulatedDequant
        }
    );
    assert!(!bf16_tr.fp8_stats().enabled);
    assert_eq!(bf16_tr.fp8_stats().active_path, Fp8TrainPath::Disabled);

    // Build deterministic 32-token batch (2 packed 16-token sequences) -> `bucket_tokens = 32`.
    let ex1 = make_causal_example(16, cfg.vocab_size, 101, 3);
    let ex2 = make_causal_example(16, cfg.vocab_size, 202, 3);
    let batch: [&CausalExample; 2] = [&ex1, &ex2];

    // Step 0 gradient cosine parity between FP8 and BF16 reference (after 1 warmup forward/bwd so
    // delayed scales calibrate from initial 1.0).
    {
        let m_b = build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 42);
        let m_f = build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 42);
        let mut tb = CausalFullTrainer::new(
            m_b,
            CausalFullConfig {
                cuda_graph: false,
                ..CausalFullConfig::default()
            },
        )
        .expect("tb");
        let mut tf = CausalFullTrainer::new(
            m_f,
            CausalFullConfig {
                cuda_graph: false,
                fp8: Fp8TrainConfig::enabled_default(),
                ..CausalFullConfig::default()
            },
        )
        .expect("tf");
        // Warmup delayed scales on step 0 without updating weights.
        let _ = tf
            .forward_backward_sft_batch(&batch, 1.0)
            .expect("fp8 scale warmup");
        tf.zero_grad().expect("zero grad");

        let _ = tb.forward_backward_sft_batch(&batch, 1.0).expect("bf16 fb");
        let _ = tf.forward_backward_sft_batch(&batch, 1.0).expect("fp8 fb");
        let gb = tb.read_grads().expect("read bf16 grads");
        let gf = tf.read_grads().expect("read fp8 grads");
        for (k, vb) in &gb {
            let vf = gf.get(k).expect("matching grad key");
            for &x in vf {
                assert!(x.is_finite(), "[{label}] non-finite FP8 grad in {k}: {x}");
            }
            let cos = cosine_sim_f32(vb, vf);
            assert!(
                cos > 0.94,
                "[{label}] FP8 vs BF16 grad cosine sim too low for {k}: {cos:.5}"
            );
        }
    }

    // 10-step full SFT convergence via single-graph `train_step_sft_batch` (exercises CUDA Graph
    // capture/replay + zero-D2H delayed scaling + guarded AdamW!).
    let mut bf16_nlls = Vec::with_capacity(10);
    let mut fp8_nlls = Vec::with_capacity(10);
    for step in 0..10_usize {
        let lr = 5e-3_f32;
        let ob = bf16_tr
            .train_step_sft_batch(&batch, 1.0, lr, true)
            .expect("bf16 train step");
        let of = fp8_tr
            .train_step_sft_batch(&batch, 1.0, lr, true)
            .expect("fp8 train step");
        let nb: f64 = ob.example_stats.iter().map(|s| s.mean_nll).sum::<f64>()
            / (ob.example_stats.len() as f64);
        let nf: f64 = of.example_stats.iter().map(|s| s.mean_nll).sum::<f64>()
            / (of.example_stats.len() as f64);
        assert!(
            nb.is_finite() && nf.is_finite(),
            "[{label}] non-finite NLL at step {step}: bf16={nb}, fp8={nf}"
        );
        bf16_nlls.push(nb);
        fp8_nlls.push(nf);
    }

    // Loss must decrease strongly and closely track BF16 curve!
    let fp8_first = fp8_nlls[0];
    let fp8_last = *fp8_nlls.last().expect("last fp8 nll");
    let bf16_first = bf16_nlls[0];
    let bf16_last = *bf16_nlls.last().expect("last bf16 nll");
    assert!(
        fp8_last < fp8_first * 0.75,
        "[{label}] FP8 loss failed to converge: first={fp8_first:.4}, last={fp8_last:.4}, \
         curve={fp8_nlls:?}"
    );
    // Monotonic step-to-step decrease after step 1 warmup.
    for w in fp8_nlls.windows(2).skip(1) {
        assert!(
            w[1] <= w[0] + 0.05,
            "[{label}] FP8 loss spiked unexpectedly: {:.4} -> {:.4} (curve={fp8_nlls:?})",
            w[0],
            w[1]
        );
    }
    assert!(
        (fp8_first - bf16_first).abs() < 0.25 && (fp8_last - bf16_last).abs() < 0.35,
        "[{label}] FP8 loss diverged from BF16: bf16=({bf16_first:.4} -> {bf16_last:.4}), \
         fp8=({fp8_first:.4} -> {fp8_last:.4})"
    );

    // Verify execution counters & device delayed-scale adaptation (including across whole-step
    // CUDA Graph replays where host encoding runs only on warmup + capture).
    let st_after = fp8_tr.fp8_stats();
    if label == "cuda" {
        let sg = fp8_tr.step_graph_stats();
        assert!(
            sg.replays() >= 5,
            "[{label}] expected >= 5 single-launch CUDA Graph replays across 10 FP8 steps, got \
             {sg:?}"
        );
    }
    if expect_hw {
        assert!(
            st_after.hw_fp8_gemms >= 400,
            "[{label}] expected >= 400 native SM89+ FP8 GEMMs across 10 steps, got {st_after:?}"
        );
    } else {
        assert!(
            st_after.emulated_fp8_gemms >= 400,
            "[{label}] expected >= 400 emulated FP8 GEMMs across 10 steps, got {st_after:?}"
        );
        assert_eq!(st_after.hw_fp8_gemms, 0);
    }

    let snaps = fp8_tr
        .sync_fp8_circuit_breakers()
        .expect("sync fp8 circuit breakers");
    assert_eq!(snaps.len(), cfg.num_hidden_layers * 7);
    let mut adapted_scales = 0_usize;
    for ps in &snaps {
        for (slot_name, s) in [("x", ps.x), ("w", ps.w), ("dy", ps.dy)] {
            assert!(
                s.scale.is_finite()
                    && s.scale > 0.0
                    && s.inv_scale.is_finite()
                    && s.inv_scale > 0.0,
                "[{label}] layer={} proj={:?} slot={slot_name} invalid scale: {s:?}",
                ps.layer,
                ps.proj
            );
            assert!(
                (s.scale * s.inv_scale - 1.0).abs() < 1e-3,
                "[{label}] scale * inv_scale != 1.0: {s:?}"
            );
            assert_eq!(s.nan_strikes, 0);
            assert!(!s.fallen_back_to_bf16);
            if (s.scale - 1.0).abs() > 1e-3 {
                adapted_scales += 1;
            }
        }
    }
    assert!(
        adapted_scales >= snaps.len() * 2,
        "[{label}] delayed scales must adapt on device from initial 1.0 (adapted={adapted_scales})"
    );

    // Verify circuit-breaker BF16 fallback & clean reset recovery.
    fp8_tr.force_fp8_bf16_fallback();
    assert_eq!(
        fp8_tr.fp8_stats().active_path,
        Fp8TrainPath::Bf16CircuitBreaker
    );
    let fb_before = fp8_tr.fp8_stats().bf16_fallback_calls;
    let out_fb = fp8_tr
        .train_step_sft_batch(&batch, 1.0, 1e-3, true)
        .expect("bf16 fallback step");
    assert!(out_fb.example_stats.iter().all(|s| s.mean_nll.is_finite()));
    assert!(fp8_tr.fp8_stats().bf16_fallback_calls > fb_before);

    fp8_tr
        .reset_fp8_circuit_breakers()
        .expect("reset circuit breakers");
    assert_eq!(
        fp8_tr.fp8_stats().active_path,
        if expect_hw {
            Fp8TrainPath::HardwareTensorCore
        } else {
            Fp8TrainPath::EmulatedDequant
        }
    );
    let before_resume = fp8_tr.fp8_stats();
    let _ = fp8_tr
        .train_step_sft_batch(&batch, 1.0, 1e-3, true)
        .expect("resumed fp8 step");
    let after_resume = fp8_tr.fp8_stats();
    if expect_hw {
        assert!(after_resume.hw_fp8_gemms > before_resume.hw_fp8_gemms);
    } else {
        assert!(after_resume.emulated_fp8_gemms > before_resume.emulated_fp8_gemms);
    }

    // Verify gradient accumulation (`grad_accum = 2`) with FP8 enabled.
    let micro_batches: [&[&CausalExample]; 2] = [&batch[..1], &batch[1..]];
    let ga_out = fp8_tr
        .train_step_sft_grad_accum(&micro_batches, 1.0, 1e-3, true)
        .expect("fp8 grad accum");
    assert!(ga_out.example_stats.iter().all(|s| s.mean_nll.is_finite()));

    // Verify checkpointing modes (`Off`, `Selective`, `Full`) all work cleanly & produce finite
    // identical-order FP8 results (recompute must NOT pollute delayed scaling history!).
    let mut mode_nlls = Vec::new();
    for ckpt in [
        CheckpointingMode::Off,
        CheckpointingMode::Selective,
        CheckpointingMode::Full,
    ] {
        let mut tr = CausalFullTrainer::new(
            build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 42),
            CausalFullConfig {
                checkpointing: ckpt,
                cuda_graph: false,
                fp8: Fp8TrainConfig::enabled_default(),
                ..CausalFullConfig::default()
            },
        )
        .expect("ckpt trainer");
        let st = tr.forward_backward_sft_batch(&batch, 1.0).expect("ckpt fb");
        let mean_nll = st.iter().map(|s| s.mean_nll).sum::<f64>() / (st.len() as f64);
        assert!(mean_nll.is_finite(), "[{label}] ckpt={ckpt:?} non-finite");
        mode_nlls.push(mean_nll);
    }
    assert!(
        (mode_nlls[0] - mode_nlls[1]).abs() < 1e-3 && (mode_nlls[0] - mode_nlls[2]).abs() < 1e-3,
        "[{label}] FP8 checkpointing modes diverged: {mode_nlls:?}"
    );

    // Verify snapshot/restore, save_state/load_state, and safetensors export roundtrip!
    let snap = fp8_tr.snapshot().expect("snapshot");
    let eval_before = fp8_tr.forward_logprobs(&ex1).expect("eval before").mean_nll;
    let tmp = tempfile::tempdir().expect("ckpt dir");
    let state_dir = tmp.path().join("fp8_state");
    fp8_tr.save_state(&state_dir, 1, 2, 77).expect("save state");
    let export_dir = tmp.path().join("fp8_export");
    fp8_tr
        .export_safetensors(&export_dir)
        .expect("export safetensors");
    assert!(export_dir.join("model.safetensors").is_file());

    // Take another step, then restore snapshot -> exact weight & eval roundtrip.
    let _ = fp8_tr
        .train_step_sft_batch(&batch, 1.0, 5e-3, false)
        .expect("extra step");
    fp8_tr.restore_snapshot(&snap).expect("restore snapshot");
    let snap_after = fp8_tr.snapshot().expect("snap after");
    assert!(
        max_full_weight_snapshot_diff(&snap, &snap_after) < 1e-6,
        "[{label}] FP8 snapshot/restore roundtrip mismatch"
    );

    let mut resumed = CausalFullTrainer::new(
        build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 999),
        CausalFullConfig {
            fp8: Fp8TrainConfig::enabled_default(),
            ..CausalFullConfig::default()
        },
    )
    .expect("fresh trainer for resume");
    resumed.load_state(&state_dir).expect("load state");
    let eval_resumed = resumed
        .forward_logprobs(&ex1)
        .expect("eval resumed")
        .mean_nll;
    assert!(
        (eval_before - eval_resumed).abs() < 0.05,
        "[{label}] save_state/load_state eval mismatch: before={eval_before:.4}, \
         resumed={eval_resumed:.4}"
    );

    // Verify Qwen2-style QKV-bias projections also work cleanly through FP8 bias epilogue!
    let mut q2_cfg = synthetic_lm_cfg(1, 4, 2, 16, 48);
    q2_cfg.family = CausalLmFamily::Qwen2;
    q2_cfg.model_type = "qwen2".to_owned();
    q2_cfg.attention_bias = true;
    let mut q2_model = build_synthetic_lm(Arc::clone(&dev), q2_cfg.clone(), 77);
    let q_bias_vals = vec![bf16::from_f32(0.05); q2_cfg.q_dim()];
    let kv_bias_vals = vec![bf16::from_f32(-0.03); q2_cfg.kv_dim()];
    q2_model.layers[0].q_bias = Some(dev.device_buffer_from_slice(&q_bias_vals).expect("qb"));
    q2_model.layers[0].k_bias = Some(dev.device_buffer_from_slice(&kv_bias_vals).expect("kb"));
    q2_model.layers[0].v_bias = Some(dev.device_buffer_from_slice(&kv_bias_vals).expect("vb"));
    let mut q2_tr = CausalFullTrainer::new(
        q2_model,
        CausalFullConfig {
            fp8: Fp8TrainConfig::enabled_default(),
            ..CausalFullConfig::default()
        },
    )
    .expect("qwen2 fp8 trainer");
    let q2_out = q2_tr
        .train_step_sft_batch(&batch, 1.0, 3e-3, true)
        .expect("qwen2 fp8 step");
    assert!(q2_out.example_stats.iter().all(|s| s.mean_nll.is_finite()));
}

fn verify_lora_fp8_and_zero_leak_sessions<B: TrainBackend>(dev: Arc<B>, label: &str) {
    let cfg = synthetic_lm_cfg(2, 4, 2, 16, 48);
    let model = Arc::new(build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 314));
    let ex1 = make_causal_example(16, cfg.vocab_size, 501, 3);
    let ex2 = make_causal_example(16, cfg.vocab_size, 502, 3);
    let batch: [&CausalExample; 2] = [&ex1, &ex2];

    for session in 0..2_usize {
        let mut bf16_lora = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                seed: 42 + session as u64,
                ..CausalLoraConfig::default()
            },
        )
        .expect("bf16 lora");
        let mut fp8_lora = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                seed: 42 + session as u64,
                fp8: Fp8TrainConfig::enabled_default(),
                ..CausalLoraConfig::default()
            },
        )
        .expect("fp8 lora");
        assert_eq!(
            fp8_lora.fp8_stats().tracked_projections,
            cfg.num_hidden_layers * 7
        );

        let mut first_nll = 0.0_f64;
        let mut last_nll = 0.0_f64;
        let mut bf16_last = 0.0_f64;
        for step in 0..6_usize {
            let ob = bf16_lora
                .train_step_sft_batch(&batch, 1.0, 1e-2, true)
                .expect("bf16 lora step");
            let of = fp8_lora
                .train_step_sft_batch(&batch, 1.0, 1e-2, true)
                .expect("fp8 lora step");
            let nb = ob.example_stats.iter().map(|s| s.mean_nll).sum::<f64>()
                / (ob.example_stats.len() as f64);
            let nf = of.example_stats.iter().map(|s| s.mean_nll).sum::<f64>()
                / (of.example_stats.len() as f64);
            assert!(nb.is_finite() && nf.is_finite());
            if step == 0 {
                first_nll = nf;
            }
            last_nll = nf;
            bf16_last = nb;
        }
        assert!(
            last_nll < first_nll,
            "[{label}] LoRA FP8 session={session} failed to reduce loss: {first_nll:.4} -> \
             {last_nll:.4}"
        );
        assert!(
            (last_nll - bf16_last).abs() < 0.35,
            "[{label}] LoRA FP8 diverged from BF16: fp8={last_nll:.4} vs bf16={bf16_last:.4}"
        );
        let snaps = fp8_lora.sync_fp8_circuit_breakers().expect("lora fp8 sync");
        assert_eq!(snaps.len(), cfg.num_hidden_layers * 7);
        assert!(
            snaps
                .iter()
                .all(|s| !s.x.fallen_back_to_bf16 && s.x.scale.is_finite())
        );
    }

    // Repeated trainer sessions must drop cleanly with zero Arc / VRAM leaks.
    assert_eq!(
        Arc::strong_count(&model),
        1,
        "[{label}] base model Arc leaked across repeated FP8 LoRA sessions"
    );
}

// ===========================================================================
// 3. Backend Entry Points (CPU + Apple Metal + NVIDIA CUDA)
// ===========================================================================

#[test]
fn test_fp8_full_ft_convergence_parity_and_lifecycle_cpu() {
    verify_full_ft_fp8_convergence_parity_and_lifecycle(Arc::new(CpuContext::new()), "cpu");
}

#[test]
fn test_fp8_lora_convergence_and_zero_leak_cpu() {
    verify_lora_fp8_and_zero_leak_sessions(Arc::new(CpuContext::new()), "cpu");
}

#[cfg(target_os = "macos")]
#[test]
fn test_fp8_full_ft_convergence_parity_and_lifecycle_metal() {
    let Ok(metal) = tensa_metal::MetalContext::new() else {
        return;
    };
    verify_full_ft_fp8_convergence_parity_and_lifecycle(Arc::new(metal), "metal");
}

#[cfg(target_os = "macos")]
#[test]
fn test_fp8_lora_convergence_and_zero_leak_metal() {
    let Ok(metal) = tensa_metal::MetalContext::new() else {
        return;
    };
    verify_lora_fp8_and_zero_leak_sessions(Arc::new(metal), "metal");
}

#[cfg(feature = "cuda")]
#[test]
fn test_fp8_full_ft_convergence_parity_and_lifecycle_cuda() {
    let Ok(cuda) = tensa_cuda::CudaContext::with_ordinal(0) else {
        return;
    };
    verify_full_ft_fp8_convergence_parity_and_lifecycle(Arc::new(cuda), "cuda");
}

#[cfg(feature = "cuda")]
#[test]
fn test_fp8_lora_convergence_and_zero_leak_cuda() {
    let Ok(cuda) = tensa_cuda::CudaContext::with_ordinal(0) else {
        return;
    };
    verify_lora_fp8_and_zero_leak_sessions(Arc::new(cuda), "cuda");
}
