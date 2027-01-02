//! Strictly orthogonal E2E tests for `strands-decider`: bundle & path security matrix (CWE-22,
//! tampered/truncated/NaN/Inf/huge weights, schema & temperature validation, shape/dtype checks),
//! adversarial prompt/criteria/image rendering & degenerate calibration metrics, 20-step
//! GRPO/RLOO/exact-expected-reward convergence & resume determinism, cross-tenant KV-cache
//! isolation, LoRA attach/train/export/tamper-reject/reload/merge/detach symmetry, BaseQuantMode
//! consistency, and 20-cycle engine zero-leak lifecycle (`clade:VP-50` D48).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

mod common;

use std::collections::BTreeMap;

use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use common::{
    TestResult,
    config::{
        craft_png_ihdr, make_whitespace_split_tokenizer, minimal_config_json,
        minimal_decision_config_json,
    },
    exact_rl_eval,
    fixtures::{
        choice_spec, decide_req, head_train_cfg, ordered_questions, sample_linear_head,
        save_bundle_and_read_manifest, score_spec, valid_manifest_for, write_custom_bundle,
        write_linear_bundle, write_mutated_manifest,
    },
    grpo_eval, ref_log_probs_f32, run_exact_rl_gd, run_sampled_grpo_gd, tamper_last_byte,
};
use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;
use tensa_strands_decider::{
    AdvantageMode, CriteriaValue, HeadArch, HeadExample, HeadTarget, HeadWeights, OrderedMap,
    QuestionKind, QuestionSpec, StrandsDeciderConfig, StrandsDeciderError, TrainedHead,
    code_probabilities,
    codes::{BOS_TOKEN_ID, TURN_CLOSE_TOKEN_ID, TURN_OPEN_TOKEN_ID},
    compute_metrics, fit_head, render_request,
    rl_train::{compute_advantages, policy_log_probs_f64},
};

// ===========================================================================
// Cross-Platform CPU Tests (30 tests)
// ===========================================================================

#[test]
fn sd01_bundle_cwe22_traversal_matrix_rejected() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let base_manifest = save_bundle_and_read_manifest(&sample_linear_head(4, 3), tmp.path())?;

    for bad_path in [
        "../secret.safetensors",
        "a/../../b.safetensors",
        "/etc/passwd",
        "..\\evil.safetensors",
        "sub/head.safetensors",
        "sub\\head.safetensors",
        "..",
        "../",
    ] {
        write_mutated_manifest(tmp.path(), &base_manifest, "weightsFile", json!(bad_path))?;
        let err = TrainedHead::load_bundle(tmp.path(), None);
        assert!(
            matches!(err, Err(StrandsDeciderError::Config(ref msg)) if msg.contains("unsafe weights_file")),
            "path `{bad_path}` must be rejected as unsafe"
        );
    }
    Ok(())
}

#[test]
fn sd02_bundle_nul_byte_and_empty_weights_file_rejected() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let base_manifest = save_bundle_and_read_manifest(&sample_linear_head(4, 3), tmp.path())?;

    for bad in ["head.safetensors\0.evil", "", ".", ".."] {
        write_mutated_manifest(tmp.path(), &base_manifest, "weightsFile", json!(bad))?;
        assert!(
            matches!(
                TrainedHead::load_bundle(tmp.path(), None),
                Err(StrandsDeciderError::Config(_))
            ),
            "weights_file `{bad:?}` must be rejected as Config error"
        );
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn sd03_bundle_escaping_symlink_to_non_safetensors_rejected_cleanly() -> TestResult {
    use std::os::unix::fs::symlink;

    let outer = tempfile::tempdir()?;
    let secret = outer.path().join("outside_secret.txt");
    std::fs::write(&secret, b"sensitive-host-secret-bytes")?;

    let bundle_dir = tempfile::tempdir()?;
    let mut manifest = save_bundle_and_read_manifest(&sample_linear_head(4, 3), bundle_dir.path())?;

    symlink(&secret, bundle_dir.path().join("escape_link.safetensors"))?;
    manifest["weightsFile"] = json!("escape_link.safetensors");
    std::fs::write(
        bundle_dir.path().join("manifest.json"),
        serde_json::to_string(&manifest)?,
    )?;
    assert!(matches!(
        TrainedHead::load_bundle(bundle_dir.path(), None),
        Err(StrandsDeciderError::Config(_))
    ));

    manifest["weightsBlake3"] = json!(
        blake3::hash(b"sensitive-host-secret-bytes")
            .to_hex()
            .to_string()
    );
    std::fs::write(
        bundle_dir.path().join("manifest.json"),
        serde_json::to_string(&manifest)?,
    )?;
    assert!(matches!(
        TrainedHead::load_bundle(bundle_dir.path(), None),
        Err(StrandsDeciderError::Config(_))
    ));
    Ok(())
}

/// The Hugging Face Hub cache stores every snapshot file as a link into `<repo>/blobs` (and in
/// shared-blob caches, `<repo>/blobs/<hash>` links further into `<hub>/blobs/<xx>/<hash>`).
#[cfg(unix)]
#[test]
fn sd03_bundle_loads_from_hf_cache_layout() -> TestResult {
    use std::os::unix::fs::symlink;

    let hub = tempfile::tempdir()?;
    let repo = hub.path().join("models--org--head");
    let blobs = repo.join("blobs");
    let snapshot = repo.join("snapshots/rev");
    std::fs::create_dir_all(&snapshot)?;
    sample_linear_head(4, 3).save_bundle(&blobs)?;
    for name in ["manifest.json", "head.safetensors"] {
        symlink(format!("../../blobs/{name}"), snapshot.join(name))?;
    }
    TrainedHead::load_bundle(&snapshot, None)?;

    let shared = hub.path().join("blobs/ab");
    std::fs::create_dir_all(&shared)?;
    let repo_weights = blobs.join("head.safetensors");
    let shared_weights = shared.join("cdef");
    std::fs::rename(&repo_weights, &shared_weights)?;
    symlink("../../blobs/ab/cdef", &repo_weights)?;
    TrainedHead::load_bundle(&snapshot, None)?;

    let evil = repo.join("evil");
    std::fs::create_dir_all(&evil)?;
    std::fs::copy(&shared_weights, evil.join("head.safetensors"))?;
    std::fs::remove_file(&repo_weights)?;
    symlink("../evil/head.safetensors", &repo_weights)?;
    assert!(matches!(
        TrainedHead::load_bundle(&snapshot, None),
        Err(StrandsDeciderError::Config(_))
    ));

    std::fs::remove_file(&repo_weights)?;
    symlink("../../blobs/ab/missing", &repo_weights)?;
    assert!(matches!(
        TrainedHead::load_bundle(&snapshot, None),
        Err(StrandsDeciderError::Io(_))
    ));
    Ok(())
}

/// Bounded reading rejects an oversized weights file inside the bundle without reading unboundedly.
#[allow(clippy::disallowed_types)]
#[test]
fn sd03_bundle_bounded_read_caps_oversized_weights() -> TestResult {
    let bundle_dir = tempfile::tempdir()?;
    sample_linear_head(4, 3).save_bundle(bundle_dir.path())?;
    let oversized = std::fs::File::create(bundle_dir.path().join("head.safetensors"))?;
    oversized.set_len(64 * 1024 * 1024 + 1)?;
    drop(oversized);

    assert!(matches!(
        TrainedHead::load_bundle(bundle_dir.path(), None),
        Err(StrandsDeciderError::Config(msg)) if msg.contains("64 MiB")
    ));
    Ok(())
}

#[test]
fn sd04_bundle_tampered_and_truncated_safetensors_rejected() -> TestResult {
    let tmp = tempfile::tempdir()?;
    sample_linear_head(4, 3).save_bundle(tmp.path())?;
    let weights_path = tmp.path().join("head.safetensors");
    let orig = std::fs::read(&weights_path)?;

    tamper_last_byte(&weights_path, 0x01)?;
    assert!(matches!(
        TrainedHead::load_bundle(tmp.path(), None),
        Err(StrandsDeciderError::Weight { ref reason, .. }) if reason.contains("blake3")
    ));

    for trunc_len in [0_usize, 8, orig.len() / 2] {
        let trunc = &orig[..trunc_len];
        write_custom_bundle(
            tmp.path(),
            valid_manifest_for(trunc, "head.safetensors", 4, 3),
            trunc,
            "head.safetensors",
        )?;
        assert!(
            matches!(
                TrainedHead::load_bundle(tmp.path(), None),
                Err(StrandsDeciderError::Weight { .. })
            ),
            "truncated len={trunc_len} must be rejected"
        );
    }
    Ok(())
}

#[test]
fn sd05_bundle_non_finite_nan_pos_inf_neg_inf_weights_rejected_on_load() -> TestResult {
    let (d, k) = (4_usize, 3_usize);
    let tmp = tempfile::tempdir()?;
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_w = vec![0.0_f32; k * d];
        bad_w[5] = bad_val;
        let mut bad_b = vec![0.0_f32; k];
        bad_b[1] = bad_val;

        let cases = [
            (bad_val, vec![0.0; k * d], vec![0.0; k]),
            (1.0, bad_w, vec![0.0; k]),
            (1.0, vec![0.0; k * d], bad_b),
        ];
        for (alpha, w, b) in cases {
            write_linear_bundle(tmp.path(), alpha, &w, &b, k, k, d)?;
            assert!(matches!(
                TrainedHead::load_bundle(tmp.path(), None),
                Err(StrandsDeciderError::Weight { .. })
            ));
        }
    }
    Ok(())
}

#[test]
fn sd06_bundle_out_of_range_huge_weights_over_1e4_rejected_on_load_and_save() -> TestResult {
    let (d, k) = (4_usize, 2_usize);

    let mut ok_head = sample_linear_head(d, k);
    if let HeadWeights::Linear { ref mut weight, .. } = ok_head.weights {
        weight[0] = 9_999.0;
        weight[1] = -9_999.0;
    }
    let tmp_ok = tempfile::tempdir()?;
    ok_head.save_bundle(tmp_ok.path())?;
    let loaded = TrainedHead::load_bundle(tmp_ok.path(), Some("sha256-prompt-v1"))?;
    assert_eq!(loaded.hidden_size, d);

    let tmp_err = tempfile::tempdir()?;
    for huge in [10_000.5_f32, -10_000.5, 1e8, -1e8] {
        let mut bad_head = sample_linear_head(d, k);
        if let HeadWeights::Linear { ref mut weight, .. } = bad_head.weights {
            weight[0] = huge;
        }
        assert!(matches!(
            bad_head.save_bundle(tmp_err.path()),
            Err(StrandsDeciderError::Weight { .. })
        ));

        let mut w = vec![0.0_f32; k * d];
        w[0] = huge;
        write_linear_bundle(tmp_err.path(), 1.0, &w, &vec![0.0; k], k, k, d)?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp_err.path(), None),
            Err(StrandsDeciderError::Weight { .. })
        ));
    }
    Ok(())
}

#[test]
fn sd07_bundle_invalid_schema_versions_and_prompt_sha256_drift_rejected() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let base_manifest = save_bundle_and_read_manifest(&sample_linear_head(4, 3), tmp.path())?;

    assert!(TrainedHead::load_bundle(tmp.path(), Some("sha256-prompt-v1")).is_ok());
    assert!(matches!(
        TrainedHead::load_bundle(tmp.path(), Some("sha256-prompt-v2")),
        Err(StrandsDeciderError::Config(ref msg)) if msg.contains("prompt fingerprint mismatch")
    ));

    for bad_schema in ["tensa.head/0", "tensa.head/2", "", "tensa.artifact/1"] {
        write_mutated_manifest(tmp.path(), &base_manifest, "schema", json!(bad_schema))?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp.path(), None),
            Err(StrandsDeciderError::Config(ref msg)) if msg.contains("unsupported head bundle schema")
        ));
    }
    Ok(())
}

#[test]
fn sd08_bundle_bad_temperature_zero_negative_nan_inf_rejected_on_load() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let base_manifest = save_bundle_and_read_manifest(&sample_linear_head(4, 3), tmp.path())?;

    for bad_temp in [json!(0.0), json!(-0.0), json!(-1.0), json!(-1e-6)] {
        write_mutated_manifest(tmp.path(), &base_manifest, "temperature", bad_temp)?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp.path(), None),
            Err(StrandsDeciderError::Config(ref msg)) if msg.contains("invalid head temperature")
        ));
    }

    for bad_json_temp in [json!(null), json!("NaN"), json!("Infinity")] {
        write_mutated_manifest(tmp.path(), &base_manifest, "temperature", bad_json_temp)?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp.path(), None),
            Err(StrandsDeciderError::Json(_))
        ));
    }
    Ok(())
}

#[test]
fn sd09_bundle_mismatched_tensor_dtype_and_shapes_rejected_on_load() -> TestResult {
    let (d, k) = (4_usize, 3_usize);
    let tmp = tempfile::tempdir()?;

    let bf16_two = vec![0_u8; 2];
    let mut views = BTreeMap::new();
    views.insert(
        "alpha".to_owned(),
        TensorView::new(Dtype::BF16, vec![1], &bf16_two)?,
    );
    let st_dtype = safetensors::serialize(&views, None)?;
    write_custom_bundle(
        tmp.path(),
        valid_manifest_for(&st_dtype, "head.safetensors", d, k),
        &st_dtype,
        "head.safetensors",
    )?;
    assert!(matches!(
        TrainedHead::load_bundle(tmp.path(), None),
        Err(StrandsDeciderError::Weight { ref reason, .. }) if reason.contains("expected F32")
    ));

    write_linear_bundle(
        tmp.path(),
        1.0,
        &vec![0.0; (k + 1) * d],
        &vec![0.0; k + 1],
        k + 1,
        k,
        d,
    )?;
    assert!(matches!(
        TrainedHead::load_bundle(tmp.path(), None),
        Err(StrandsDeciderError::Weight { ref reason, .. }) if reason.contains("expected shape")
    ));
    Ok(())
}

#[test]
fn sd10_head_predict_rejects_mismatched_hidden_dim_and_class_counts() {
    let linear = sample_linear_head(8, 3);
    assert!(linear.predict_logits(&[0.0; 7], &[0.1, 0.2, 0.3]).is_err());
    assert!(linear.predict_logits(&[0.0; 9], &[0.1, 0.2, 0.3]).is_err());
    assert!(linear.predict_logits(&[0.0; 8], &[0.1, 0.2]).is_err());
    assert!(linear.predict_logits(&[0.0; 8], &[]).is_err());

    let p_exact = linear.predict_probs(&[0.0; 8], &[0.1, 0.2, 0.3]);
    let p_prefix = linear.predict_probs(&[0.0; 8], &[0.1, 0.2, 0.3, 99.0]);
    assert!(p_exact.is_ok() && p_prefix.is_ok());
    if let (Ok(a), Ok(b)) = (p_exact, p_prefix) {
        assert_eq!(a, b);
    }

    let temp_only = TrainedHead {
        name: "t".to_owned(),
        kind: QuestionKind::Noul,
        options: vec!["false".into(), "true".into()],
        hidden_size: 8,
        base_temperature: 1.0,
        temperature: 1.0,
        arch: HeadArch::TempOnly,
        prompt_sha256: None,
        weights: HeadWeights::TempOnly,
    };
    assert!(temp_only.predict_probs(&[0.0; 8], &[0.1]).is_err());
    assert!(temp_only.predict_probs(&[0.0; 7], &[0.1, 0.2]).is_err());
    assert!(temp_only.predict_probs(&[0.0; 8], &[0.1, 0.2]).is_ok());
}

#[test]
fn sd11_config_load_rejects_bad_temperatures_and_missing_or_corrupt_files() -> TestResult {
    let tmp = tempfile::tempdir()?;
    std::fs::write(
        tmp.path().join("config.json"),
        minimal_config_json(false).to_string(),
    )?;
    assert!(matches!(
        StrandsDeciderConfig::load_from_dir(tmp.path()),
        Err(StrandsDeciderError::Io(_))
    ));

    for (temp, attn) in [
        (0.0, "prefix_bidir"),
        (-1.0, "prefix_bidir"),
        (1.0, "causal"),
    ] {
        std::fs::write(
            tmp.path().join("decision_config.json"),
            minimal_decision_config_json(&["text"], temp, attn).to_string(),
        )?;
        assert!(matches!(
            StrandsDeciderConfig::load_from_dir(tmp.path()),
            Err(StrandsDeciderError::Config(_))
        ));
    }

    std::fs::write(
        tmp.path().join("decision_config.json"),
        minimal_decision_config_json(&["text"], 1.25, "prefix_bidir").to_string(),
    )?;
    let mut cfg = StrandsDeciderConfig::load_from_dir(tmp.path())?;
    for bad in [0.0_f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        cfg.decision.temperature = bad;
        assert!(matches!(
            cfg.validate(),
            Err(StrandsDeciderError::Config(_))
        ));
    }
    Ok(())
}

#[test]
fn sd12_bundle_save_load_preserves_exact_predictions_across_noul_choice_score() -> TestResult {
    let d = 6_usize;
    let make_ex = |kind: QuestionKind, k: usize, n: usize| -> Vec<HeadExample> {
        (0..n)
            .map(|i| {
                let c = i % k;
                let mut h = vec![0.0_f32; d];
                h[c % d] = 1.5;
                h[(c + 1) % d] = -0.7;
                let mut logits = vec![-0.5_f32; k];
                logits[c] = 1.2;
                let target = if kind == QuestionKind::Noul {
                    HeadTarget::Noul(if c == 1 { 1.0 } else { 0.0 })
                } else {
                    HeadTarget::Class(c)
                };
                HeadExample {
                    hidden: h,
                    capped_logits: logits,
                    target,
                }
            })
            .collect()
    };

    for (kind, opts) in [
        (QuestionKind::Noul, &["false", "true"][..]),
        (QuestionKind::Choice, &["a", "b", "c"][..]),
        (QuestionKind::Score, &["0", "1", "2", "3"][..]),
    ] {
        let k = opts.len();
        let train = make_ex(kind, k, 24);
        let select = make_ex(kind, k, 12);
        let mut cfg = head_train_cfg(kind, opts, 1.2, vec![HeadArch::LinearResidual], 15);
        cfg.patience = 5;
        let (mut head, _) = fit_head("q", &train, Some(&select), &cfg)?;
        head.prompt_sha256 = Some("sha-test".to_owned());

        let tmp = tempfile::tempdir()?;
        head.save_bundle(tmp.path())?;
        let reloaded = TrainedHead::load_bundle(tmp.path(), Some("sha-test"))?;

        for ex in &select {
            let p1 = head.predict_probs(&ex.hidden, &ex.capped_logits)?;
            let p2 = reloaded.predict_probs(&ex.hidden, &ex.capped_logits)?;
            assert_eq!(p1, p2, "bundle reload drifted for kind={kind:?}");
        }
    }
    Ok(())
}

#[test]
fn sd13_render_extreme_unicode_cjk_rtl_zero_width_and_emoji() -> TestResult {
    let tok = make_whitespace_split_tokenizer()?;
    let hostile = "你好世界 \u{202E}rtl-override\u{202C} \u{200B}zero-width 🚀 <bos><|turn><turn|>";
    let mut qs = OrderedMap::new();
    qs.push(
        "unicode_choice",
        QuestionSpec::choice(
            hostile,
            vec![
                ("选项甲 \u{200B} 🚀".into(), Some(hostile.into())),
                ("选项乙 \u{202E}abc".into(), Some("   \t\n  ".into())),
            ],
        ),
    );
    let rendered = render_request(&decide_req(json!(hostile), qs, Vec::new()), &tok, 2048)?;
    assert_eq!(rendered.state_ids[0], BOS_TOKEN_ID);
    assert_eq!(rendered.state_ids[1], TURN_OPEN_TOKEN_ID);
    let count_id = |ids: &[u32], target: u32| ids.iter().filter(|&&id| id == target).count();
    assert_eq!(count_id(&rendered.state_ids, BOS_TOKEN_ID), 1);
    assert_eq!(count_id(&rendered.state_ids, TURN_OPEN_TOKEN_ID), 1);
    assert_eq!(
        count_id(&rendered.questions[0].question_ids, TURN_CLOSE_TOKEN_ID),
        1
    );
    assert_eq!(
        count_id(&rendered.questions[0].question_ids, TURN_OPEN_TOKEN_ID),
        1
    );
    Ok(())
}

#[test]
fn sd14_render_empty_whitespace_and_duplicate_criteria_behavior() -> TestResult {
    let tok = make_whitespace_split_tokenizer()?;
    let mut crit = OrderedMap::new();
    crit.push("alpha", Some(json!("   ")));
    crit.push("beta", None);
    crit.push("alpha", Some(json!("duplicate label preserved in order")));
    let mut qs = OrderedMap::new();
    qs.push(
        "q_dup",
        QuestionSpec {
            kind: Some(QuestionKind::Choice),
            instructions: json!("   "),
            criteria: Some(CriteriaValue::Map(crit)),
        },
    );
    let rendered = render_request(&decide_req(json!(""), qs, Vec::new()), &tok, 1024)?;
    assert_eq!(rendered.questions.len(), 1);
    assert_eq!(
        rendered.questions[0].options,
        vec!["alpha", "beta", "alpha"]
    );
    assert_eq!(rendered.questions[0].codes, vec!["A", "B", "C"]);
    assert_eq!(rendered.questions[0].descriptions[0], "");
    assert_eq!(rendered.questions[0].descriptions[1], "");
    Ok(())
}

#[test]
fn sd15_render_multi_question_batch_ordering_and_max_length_exact_boundary() -> TestResult {
    let tok = make_whitespace_split_tokenizer()?;
    let req = decide_req(
        json!("billing refund urgent"),
        ordered_questions(vec![
            ("q1_noul", QuestionSpec::noul("urgent refund")),
            (
                "q2_choice",
                choice_spec("pick", &[("alpha", None), ("beta", None)]),
            ),
            ("q3_score", score_spec("rate", &["low", "mid", "high"])),
            ("q4_noul_2", QuestionSpec::noul("billing")),
            (
                "q5_choice_2",
                choice_spec("pick2", &[("gamma", None), ("delta", None)]),
            ),
        ]),
        Vec::new(),
    );

    let full = render_request(&req, &tok, 4096)?;
    let names: Vec<&str> = full.questions.iter().map(|q| q.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "q1_noul",
            "q2_choice",
            "q3_score",
            "q4_noul_2",
            "q5_choice_2"
        ]
    );

    let max_q_total = full
        .questions
        .iter()
        .map(|q| full.state_ids.len() + q.question_ids.len())
        .max()
        .unwrap_or(0);
    assert!(render_request(&req, &tok, max_q_total).is_ok());
    assert!(matches!(
        render_request(&req, &tok, max_q_total - 1),
        Err(StrandsDeciderError::InvalidRequest(ref msg)) if msg.contains("exceeds limit")
    ));
    Ok(())
}

#[test]
fn sd16_render_rejects_corrupt_and_oversized_images_in_request() -> TestResult {
    let tok = make_whitespace_split_tokenizer()?;
    for bad_img in [
        "!!!bad-base64!!!".to_owned(),
        B64.encode(b"not an image"),
        B64.encode(craft_png_ihdr(100_000, 100_000)),
        B64.encode(craft_png_ihdr(0, 16)),
    ] {
        let mut qs = OrderedMap::new();
        qs.push("q", QuestionSpec::noul("urgent"));
        assert!(
            render_request(&decide_req(json!("state"), qs, vec![bad_img]), &tok, 4096).is_err()
        );
    }
    Ok(())
}

#[test]
fn sd17_metrics_degenerate_all_correct_and_all_wrong_exact_values() {
    let targets = vec![
        HeadTarget::Class(0),
        HeadTarget::Class(1),
        HeadTarget::Class(2),
    ];
    let m_ok = compute_metrics(
        QuestionKind::Choice,
        3,
        &[
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ],
        &targets,
    );
    assert_eq!(m_ok.count, 3);
    assert!((m_ok.accuracy - 1.0).abs() < 1e-12);
    assert!((m_ok.macro_f1 - 1.0).abs() < 1e-12);
    assert!(m_ok.brier.abs() < 1e-12);
    assert!(m_ok.ece.abs() < 1e-12);
    assert!(m_ok.nll.abs() < 1e-10);

    let m_bad = compute_metrics(
        QuestionKind::Choice,
        3,
        &[
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![1.0, 0.0, 0.0],
        ],
        &targets,
    );
    assert!((m_bad.accuracy - 0.0).abs() < 1e-12);
    assert!((m_bad.macro_f1 - 0.0).abs() < 1e-12);
    assert!((m_bad.brier - 2.0).abs() < 1e-12);
    assert!((m_bad.ece - 1.0).abs() < 1e-12);
    assert!(m_bad.nll.is_finite() && m_bad.nll > 20.0);
}

#[test]
fn sd18_metrics_single_class_support_and_empty_input_no_nan() {
    let empty = compute_metrics(QuestionKind::Choice, 5, &[], &[]);
    assert_eq!(empty.count, 0);
    assert_eq!(empty.accuracy, 0.0);
    assert_eq!(empty.macro_f1, 0.0);
    assert_eq!(empty.nll, 0.0);
    assert_eq!(empty.brier, 0.0);
    assert_eq!(empty.ece, 0.0);

    let m = compute_metrics(
        QuestionKind::Choice,
        5,
        &vec![vec![0.05, 0.05, 0.80, 0.05, 0.05]; 4],
        &[HeadTarget::Class(2); 4],
    );
    assert_eq!(m.count, 4);
    assert!((m.accuracy - 1.0).abs() < 1e-12);
    assert!((m.macro_f1 - 1.0).abs() < 1e-12);
    assert!((m.ece - 0.20).abs() < 1e-12);
    assert!(m.nll.is_finite() && m.brier.is_finite());
}

#[test]
fn sd19_metrics_extreme_logits_pos_neg_1000_and_zero_prob_guard() {
    let probs = code_probabilities(&[1000.0, -1000.0, 0.0], 30.0, 1.0);
    assert_eq!(probs.len(), 3);
    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    assert!(probs[0] > 0.9999);

    let m_noul = compute_metrics(
        QuestionKind::Noul,
        2,
        &[vec![1.0, 0.0]],
        &[HeadTarget::Noul(1.0)],
    );
    assert!(m_noul.nll.is_finite() && m_noul.nll > 20.0);
}

#[test]
fn sd20_metrics_uniform_and_ordinal_score_brier_ece_exact_closed_form() {
    for k in [2_usize, 4, 10] {
        let p = 1.0 / (k as f64);
        let probs = vec![vec![p; k]; k];
        let targets: Vec<HeadTarget> = (0..k).map(HeadTarget::Class).collect();
        let m = compute_metrics(QuestionKind::Score, k, &probs, &targets);
        assert!(
            (m.nll - (k as f64).ln()).abs() < 1e-9,
            "k={k} nll={}",
            m.nll
        );
        assert!(
            (m.brier - ((k - 1) as f64) / (k as f64)).abs() < 1e-9,
            "k={k} brier={}",
            m.brier
        );
        assert!((m.accuracy - p).abs() < 1e-12);
        assert!(m.ece.abs() < 1e-12, "k={k} ece={}", m.ece);
    }
}

#[test]
fn sd21_rl_20_step_grpo_normalized_convergence_and_fixed_seed_determinism() -> TestResult {
    let run_20_steps = |seed: u64| -> Result<(Vec<f32>, f64), Box<dyn std::error::Error>> {
        let mut logits = vec![0.0_f32; 4];
        let ref_lp = ref_log_probs_f32(&logits, 30.0, 1.0)?;
        run_sampled_grpo_gd(
            &mut logits,
            &ref_lp,
            &[0.0, 0.2, 1.0, 0.1],
            AdvantageMode::GrpoNormalized,
            16,
            0.01,
            1.2,
            20,
            seed,
        )?;
        let (final_probs, _, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
        Ok((logits, final_probs[2]))
    };

    let (l1, p1) = run_20_steps(2026)?;
    let (l2, p2) = run_20_steps(2026)?;
    assert_eq!(l1, l2, "fixed-seed GRPO must be bit-for-bit deterministic");
    assert!(
        p1 > 0.85,
        "optimal action prob should exceed 0.85, got {p1}"
    );
    assert_eq!(p1, p2);
    Ok(())
}

#[test]
fn sd22_rl_20_step_rloo_convergence_and_asymmetric_reward_scale_preservation() -> TestResult {
    let logits = [0.2_f32, -0.1, 0.0, 0.3];
    let ref_lp = ref_log_probs_f32(&logits, 30.0, 1.0)?;

    let actions = [0, 1, 2, 3];
    let old_lp: Vec<f32> = actions.iter().map(|&a| ref_lp[a]).collect();
    let r1 = [-1.0_f32, 0.0, 0.5, 2.0];
    let r10: Vec<f32> = r1.iter().map(|x| x * 10.0).collect();

    let eval_rloo = |r: &[f32]| {
        grpo_eval(
            &logits,
            &ref_lp,
            &actions,
            &old_lp,
            &compute_advantages(r, AdvantageMode::Rloo),
            0.2,
            0.2,
            0.0,
            0.0,
        )
    };
    let (g1, g10) = (eval_rloo(&r1)?, eval_rloo(&r10)?);
    for (a, b) in g1.d_logits_raw.iter().zip(&g10.d_logits_raw) {
        assert!(
            (a * 10.0 - b).abs() < 1e-4,
            "RLOO must preserve reward scale"
        );
    }

    let mut z = vec![0.0_f32; 4];
    run_sampled_grpo_gd(
        &mut z,
        &ref_lp,
        &[-10.0, 0.0, 1.0, 5.0],
        AdvantageMode::Rloo,
        16,
        0.01,
        0.25,
        20,
        77,
    )?;
    let (final_p, _, _) = policy_log_probs_f64(&z, 30.0, 1.0)?;
    assert!(
        final_p[3] > 0.85,
        "RLOO should converge to action 3: {final_p:?}"
    );
    assert!(
        final_p[0] < 0.02,
        "RLOO should suppress -10 penalty action 0: {final_p:?}"
    );
    Ok(())
}

#[test]
fn sd23_rl_20_step_exact_expected_reward_monotonic_convergence_zero_variance() -> TestResult {
    let mut z = vec![0.0_f32; 5];
    let ref_lp = ref_log_probs_f32(&z, 30.0, 1.0)?;
    run_exact_rl_gd(
        &mut z,
        &ref_lp,
        &[-2.0, 0.0, 0.5, 3.0, 1.0],
        0.02,
        0.0,
        0.8,
        20,
        true,
    )?;
    let (probs, _, _) = policy_log_probs_f64(&z, 30.0, 1.0)?;
    assert!(
        probs[3] > 0.95,
        "exact RL must strongly concentrate on optimal action 3: {probs:?}"
    );
    Ok(())
}

#[test]
fn sd24_rl_resume_parity_10_plus_10_steps_equals_20_contiguous_steps() -> TestResult {
    let rewards = [-1.0_f32, 0.2, 2.5, 0.5];
    let init_z = vec![0.1_f32, -0.2, 0.0, 0.3];
    let ref_lp = ref_log_probs_f32(&init_z, 30.0, 1.0)?;

    let step_once = |z: &mut [f32]| -> Result<f64, Box<dyn std::error::Error>> {
        let out = exact_rl_eval(z, &ref_lp, &rewards, 0.05, 0.01)?;
        for (zi, gi) in z.iter_mut().zip(&out.d_logits_raw) {
            *zi -= 0.5 * gi;
        }
        Ok(out.total_loss)
    };

    let mut z_contig = init_z.clone();
    let mut loss_contig = 0.0;
    for _ in 0..20 {
        loss_contig = step_once(&mut z_contig)?;
    }

    let mut z_split = init_z;
    for _ in 0..10 {
        let _ = step_once(&mut z_split)?;
    }
    let mut z_resumed: Vec<f32> = serde_json::from_str(&serde_json::to_string(&z_split)?)?;
    let mut loss_resumed = 0.0;
    for _ in 0..10 {
        loss_resumed = step_once(&mut z_resumed)?;
    }

    assert_eq!(z_contig, z_resumed);
    assert_eq!(loss_contig.to_bits(), loss_resumed.to_bits());
    Ok(())
}

#[test]
fn sd25_rl_kl_regularization_monotonic_pull_toward_reference_policy() -> TestResult {
    let ref_lp = ref_log_probs_f32(&[0.0_f32; 4], 30.0, 1.0)?;
    let rewards = [0.0_f32, 0.0, 2.0, 0.0];

    let mut prev_kl = f64::INFINITY;
    for kl_coef in [0.0_f32, 0.2, 1.0, 5.0] {
        let mut z = vec![-1.0_f32, -1.0, 2.5, -1.0];
        run_exact_rl_gd(&mut z, &ref_lp, &rewards, kl_coef, 0.0, 0.3, 10, false)?;
        let final_out = exact_rl_eval(&z, &ref_lp, &rewards, kl_coef, 0.0)?;
        assert!(
            final_out.kl <= prev_kl + 1e-6,
            "kl_coef={kl_coef} post-KL {} did not decrease vs {prev_kl}",
            final_out.kl
        );
        prev_kl = final_out.kl;
    }
    Ok(())
}

#[test]
fn sd26_rl_ppo_clipping_asymmetric_bounds_and_clip_fraction_accounting() -> TestResult {
    let logits = [1.5_f32, -0.5, 0.0];
    let (_, lp, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
    let ref_lp: Vec<f32> = lp.iter().map(|&x| x as f32).collect();

    let out = grpo_eval(
        &logits,
        &ref_lp,
        &[0, 1, 2],
        &[(lp[0] - 0.5) as f32, (lp[1] + 0.2) as f32, lp[2] as f32],
        &[1.0, -1.0, 0.5],
        0.1,
        0.4,
        0.0,
        0.0,
    )?;
    assert!((out.clip_fraction - 2.0 / 3.0).abs() < 1e-9);
    assert!(out.d_logits_raw.iter().all(|g| g.is_finite()));
    Ok(())
}

#[test]
fn sd27_rl_unanimous_group_rewards_zero_advantage_and_pure_kl_gradient() -> TestResult {
    let unanimous = [1.0_f32; 8];
    for mode in [
        AdvantageMode::GrpoNormalized,
        AdvantageMode::Rloo,
        AdvantageMode::RawCentered,
    ] {
        let adv = compute_advantages(&unanimous, mode);
        assert!(
            adv.iter().all(|&a| a.abs() < 1e-7),
            "mode={mode:?} adv={adv:?}"
        );
    }

    let logits = [1.0_f32, -1.0, 0.5];
    let (_, lp, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
    let out = grpo_eval(
        &logits,
        &[-1.0986_f32; 3],
        &[0, 1, 2],
        &[lp[0] as f32, lp[1] as f32, lp[2] as f32],
        &[0.0, 0.0, 0.0],
        0.2,
        0.2,
        0.5,
        0.0,
    )?;
    assert_eq!(out.pg_loss, 0.0);
    assert!(out.kl > 0.0);
    assert!((out.total_loss - 0.5 * out.kl).abs() < 1e-12);
    Ok(())
}

#[test]
fn sd28_rl_invalid_temperature_and_extreme_log_ratio_clamping_safety() -> TestResult {
    for bad_t in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
        assert!(policy_log_probs_f64(&[1.0, 2.0], 30.0, bad_t).is_err());
    }
    assert!(policy_log_probs_f64(&[], 30.0, 1.0).is_err());

    let out = grpo_eval(
        &[0.5_f32, -0.5],
        &[-0.693_f32, -0.693],
        &[0, 1],
        &[-1000.0, 1000.0],
        &[1.0, -1.0],
        0.2,
        0.2,
        0.1,
        0.05,
    )?;
    assert!(out.total_loss.is_finite());
    assert!(out.mean_ratio.is_finite());
    assert!(out.d_logits_raw.iter().all(|g| g.is_finite()));
    Ok(())
}

// ===========================================================================
// Metal GPU E2E Tests (17 tests, strictly gated off CUDA / Linux)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{collections::HashMap, sync::Arc};

    use serde_json::json;
    use tensa_core::Backend;
    use tensa_strands_decider::{
        AdvantageMode, BaseQuantMode, HeadArch, HeadExample, HeadTarget, HeadTrainConfig,
        LoraConfig, LoraExample, LoraTarget, LoraTrainer, QuestionKind, RlConfig, RlTrainer,
        StrandsDeciderError, StrandsDeciderModel, fit_head,
    };

    use super::common::{
        TestResult,
        fixtures::{
            extract_answer_probs, multi_question_request, response_probs, single_choice_request,
        },
        max_diff_f32, max_diff_f64,
        metal::{
            copy_and_tamper_peft, load_fresh_arc_model, load_fresh_model, shared_bf16_model,
            shared_ckpt_dir, shared_metal, small_lora_config, train_lora_steps,
        },
    };

    #[test]
    fn m01_cross_tenant_kv_cache_isolation_10_alternating_turns_zero_drift() -> TestResult {
        let model = load_fresh_model()?;
        let req_a = multi_question_request("tenant_a billing refund urgent vip");
        let req_b = multi_question_request("tenant_b shipping delay ok support");

        let base_a = model.decide(&req_a, "m")?;
        assert!(!base_a.usage.state_cache_hit);
        let base_b = model.decide(&req_b, "m")?;
        assert!(!base_b.usage.state_cache_hit);
        assert_eq!(model.state_kv_cache_stats().0, 2);

        let (base_a_probs, base_b_probs) = (response_probs(&base_a), response_probs(&base_b));

        for turn in 0..10_usize {
            for (tag, req, expected) in [("A", &req_a, &base_a_probs), ("B", &req_b, &base_b_probs)]
            {
                let cur = model.decide(req, "m")?;
                assert!(
                    cur.usage.state_cache_hit,
                    "turn {turn} tenant {tag} should hit cache"
                );
                for (q_idx, (bp, cp)) in expected.iter().zip(&response_probs(&cur)).enumerate() {
                    assert!(
                        max_diff_f64(bp, cp) < 1e-6,
                        "tenant {tag} drifted at turn {turn} q={q_idx}: {bp:?} vs {cp:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn m02_cross_tenant_mid_flight_cache_clear_and_repopulate_parity() -> TestResult {
        let model = load_fresh_model()?;
        let req_a = multi_question_request("tenant_a fraud critical");
        let req_b = multi_question_request("tenant_b upgrade renew");

        let (a1, b1) = (model.decide(&req_a, "m")?, model.decide(&req_b, "m")?);
        assert_eq!(model.state_kv_cache_stats().0, 2);
        assert!(model.state_kv_cache_stats().1 > 0);

        model.clear_state_kv_cache();
        assert_eq!(model.state_kv_cache_stats(), (0, 0));

        let (a2, b2) = (model.decide(&req_a, "m")?, model.decide(&req_b, "m")?);
        assert!(!a2.usage.state_cache_hit && !b2.usage.state_cache_hit);

        for (r1, r2) in [(&a1, &a2), (&b1, &b2)] {
            for (p1, p2) in response_probs(r1).iter().zip(&response_probs(r2)) {
                assert!(max_diff_f64(p1, p2) < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn m03_cross_tenant_lru_eviction_and_same_prefix_different_questions_isolation() -> TestResult {
        let model = load_fresh_model()?;
        let req_prefix_q1 = multi_question_request("tenant_a invoice billing");
        let req_prefix_q2 = single_choice_request("tenant_a invoice billing");

        let r1 = model.decide(&req_prefix_q1, "m")?;
        assert!(!r1.usage.state_cache_hit);
        let r2 = model.decide(&req_prefix_q2, "m")?;
        assert!(r2.usage.state_cache_hit);
        let q1_queue = extract_answer_probs(&r1.answers.0[1].1);
        let q2_queue = extract_answer_probs(&r2.answers.0[0].1);
        assert!(max_diff_f64(&q1_queue, &q2_queue) < 1e-6);

        for i in 0..20_usize {
            let state = format!("tenant_c invoice billing step_{i} urgent");
            let r = model.decide(&single_choice_request(&state), "m")?;
            assert_eq!(r.answers.len(), 1);
        }
        let r1_after = model.decide(&req_prefix_q1, "m")?;
        assert!(max_diff_f64(&extract_answer_probs(&r1_after.answers.0[1].1), &q1_queue) < 1e-6);
        Ok(())
    }

    #[test]
    fn m04_cross_tenant_concurrent_8_threads_decide_isolation() -> TestResult {
        let model = Arc::clone(shared_bf16_model());
        let req_a = multi_question_request("tenant_a billing urgent vip");
        let req_b = multi_question_request("tenant_b shipping cancel ok");
        let exp_a = response_probs(&model.decide(&req_a, "m")?);
        let exp_b = response_probs(&model.decide(&req_b, "m")?);

        let threads: Vec<_> = (0..8_usize)
            .map(|tid| {
                let m = Arc::clone(&model);
                let (req, exp) = if tid % 2 == 0 {
                    (req_a.clone(), exp_a.clone())
                } else {
                    (req_b.clone(), exp_b.clone())
                };
                std::thread::spawn(move || -> Result<(), String> {
                    for _ in 0..4 {
                        let resp = m.decide(&req, "m").map_err(|e| e.to_string())?;
                        for (i, got) in response_probs(&resp).iter().enumerate() {
                            if max_diff_f64(got, &exp[i]) >= 1e-6 {
                                return Err(format!(
                                    "tid={tid} q={i} drifted: {got:?} vs {:?}",
                                    exp[i]
                                ));
                            }
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        for th in threads {
            match th.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => return Err(e.into()),
                Err(_) => return Err("thread panicked".into()),
            }
        }
        Ok(())
    }

    #[test]
    fn m05_lora_attach_init_zero_matches_base_reference_bit_for_bit() -> TestResult {
        let model = load_fresh_arc_model()?;
        let ex = LoraExample::from_request(
            &model,
            &single_choice_request("tenant_a billing refund"),
            1,
        )?;
        let mut trainer = LoraTrainer::new(Arc::clone(&model), small_lora_config(101))?;

        let base_ref = trainer.forward_base_reference(&ex)?;
        let with_zero_lora = trainer.forward_example(&ex)?;
        assert!(
            max_diff_f32(&base_ref.raw_logits, &with_zero_lora.raw_logits) < 1e-4,
            "step-0 LoRA (B=0) must match base reference"
        );
        Ok(())
    }

    #[test]
    fn m06_lora_full_lifecycle_attach_train_export_tamper_reject_reload_merge_parity() -> TestResult
    {
        let model = load_fresh_arc_model()?;
        let ex = LoraExample::from_request(
            &model,
            &single_choice_request("tenant_a billing refund urgent"),
            2,
        )?;
        let cfg = small_lora_config(42);
        let mut trainer = LoraTrainer::new(Arc::clone(&model), cfg.clone())?;

        let init_out = trainer.forward_example(&ex)?;
        let _ = train_lora_steps(&mut trainer, &ex, 6, 2e-2)?;
        let trained_out = trainer.forward_example(&ex)?;
        assert!(
            trained_out.nll < init_out.nll,
            "LoRA training should decrease nll: {} -> {}",
            init_out.nll,
            trained_out.nll
        );

        let export_dir = tempfile::tempdir()?;
        trainer.export_peft(export_dir.path(), "sha-lifecycle-v1")?;

        let tamper_dir = tempfile::tempdir()?;
        copy_and_tamper_peft(export_dir.path(), tamper_dir.path(), 0xFF)?;

        let mut fresh_trainer = LoraTrainer::new(Arc::clone(&model), cfg)?;
        assert!(matches!(
            fresh_trainer.load_peft(tamper_dir.path()),
            Err(StrandsDeciderError::Weight { ref reason, .. }) if reason.contains("BLAKE3")
        ));
        let fresh_model = load_fresh_model()?;
        assert!(matches!(
            fresh_model.apply_peft_adapter(tamper_dir.path()),
            Err(StrandsDeciderError::Weight { ref reason, .. }) if reason.contains("BLAKE3")
        ));

        fresh_trainer.load_peft(export_dir.path())?;
        let reloaded_out = fresh_trainer.forward_example(&ex)?;
        assert!(
            max_diff_f32(&trained_out.raw_logits, &reloaded_out.raw_logits) < 1e-3,
            "reloaded LoRA logits drifted"
        );

        let merged_model = StrandsDeciderModel::load_with_peft_adapter(
            shared_metal(),
            shared_ckpt_dir(),
            export_dir.path(),
        )?;
        let merged_probs = merged_model.forward_token_ids(
            &ex.state_ids,
            &[&ex.question_ids],
            &[ex.num_options],
        )?;
        let lora_probs = tensa_strands_decider::code_probabilities(
            &trained_out.raw_logits,
            model.config().decision.final_logit_softcapping,
            model.config().decision.temperature,
        );
        assert!(
            max_diff_f64(&merged_probs[0], &lora_probs) < 0.03,
            "merged base probs {:?} diverged from base+LoRA {:?}",
            merged_probs[0],
            lora_probs
        );
        Ok(())
    }

    #[test]
    fn m07_lora_detach_without_merge_restores_original_base_logits_bit_for_bit() -> TestResult {
        let model = load_fresh_arc_model()?;
        let ex = LoraExample::from_request(
            &model,
            &single_choice_request("tenant_a billing urgent"),
            0,
        )?;

        let orig_probs =
            model.forward_token_ids(&ex.state_ids, &[&ex.question_ids], &[ex.num_options])?;
        model.clear_state_kv_cache();

        {
            let mut trainer = LoraTrainer::new(Arc::clone(&model), small_lora_config(7))?;
            let _ = train_lora_steps(&mut trainer, &ex, 5, 3e-2)?;
            let adapted = trainer.forward_example(&ex)?;
            let base_ref = trainer.forward_base_reference(&ex)?;
            assert!(max_diff_f32(&adapted.raw_logits, &base_ref.raw_logits) > 1e-3);
        }

        model.clear_state_kv_cache();
        let after_detach =
            model.forward_token_ids(&ex.state_ids, &[&ex.question_ids], &[ex.num_options])?;
        assert_eq!(
            orig_probs, after_detach,
            "detach must restore base logits bit-for-bit"
        );
        Ok(())
    }

    #[test]
    fn m08_lora_merge_into_base_bf16_matches_apply_peft_adapter() -> TestResult {
        let m1 = load_fresh_arc_model()?;
        let ex =
            LoraExample::from_request(&m1, &single_choice_request("tenant_b fraud critical"), 1)?;
        let mut trainer = LoraTrainer::new(Arc::clone(&m1), small_lora_config(99))?;
        let _ = train_lora_steps(&mut trainer, &ex, 4, 2e-2)?;
        let dir = tempfile::tempdir()?;
        trainer.export_peft(dir.path(), "sha-merge-cmp")?;

        assert!(trainer.merge_into_base_bf16()? > 0);
        m1.clear_state_kv_cache();
        let p1 = m1.forward_token_ids(&ex.state_ids, &[&ex.question_ids], &[ex.num_options])?;

        let m2 = StrandsDeciderModel::load_with_peft_adapter(
            shared_metal(),
            shared_ckpt_dir(),
            dir.path(),
        )?;
        let p2 = m2.forward_token_ids(&ex.state_ids, &[&ex.question_ids], &[ex.num_options])?;
        assert!(
            max_diff_f64(&p1[0], &p2[0]) < 1e-4,
            "merge_into_base_bf16 {:?} vs load_with_peft_adapter {:?}",
            p1[0],
            p2[0]
        );
        Ok(())
    }

    #[test]
    fn m09_lora_quantized_base_rejects_inplace_merge_and_apply_peft_adapter() -> TestResult {
        let bf16_model = load_fresh_arc_model()?;
        let trainer_bf16 = LoraTrainer::new(bf16_model, small_lora_config(13))?;
        let adapter_dir = tempfile::tempdir()?;
        trainer_bf16.export_peft(adapter_dir.path(), "sha-q-reject")?;

        for qmode in [
            BaseQuantMode::Q8 { group_size: 32 },
            BaseQuantMode::Q4 { group_size: 32 },
        ] {
            let qmodel = Arc::new(StrandsDeciderModel::load_with_quant(
                shared_metal(),
                shared_ckpt_dir(),
                qmode,
            )?);
            assert!(matches!(
                qmodel.apply_peft_adapter(adapter_dir.path()),
                Err(StrandsDeciderError::Config(ref msg)) if msg.contains("quantized")
            ));
            let qtrainer = LoraTrainer::new(Arc::clone(&qmodel), small_lora_config(13))?;
            assert!(matches!(
                qtrainer.merge_into_base_bf16(),
                Err(StrandsDeciderError::Config(ref msg)) if msg.contains("quantized")
            ));
        }
        Ok(())
    }

    #[test]
    fn m10_base_quant_mode_bf16_q8_q4_memory_ordering_and_decision_consistency() -> TestResult {
        let load_q =
            |mode| StrandsDeciderModel::load_with_quant(shared_metal(), shared_ckpt_dir(), mode);
        let bf16 = load_q(BaseQuantMode::Bf16)?;
        let q8 = load_q(BaseQuantMode::Q8 { group_size: 32 })?;
        let q4 = load_q(BaseQuantMode::Q4 { group_size: 32 })?;

        assert!(
            q4.linear_memory_bytes() < q8.linear_memory_bytes()
                && q8.linear_memory_bytes() < bf16.linear_memory_bytes(),
            "expected Q4 ({}) < Q8 ({}) < BF16 ({})",
            q4.linear_memory_bytes(),
            q8.linear_memory_bytes(),
            bf16.linear_memory_bytes()
        );

        let req = multi_question_request("tenant_a billing refund urgent");
        let p_bf16 = response_probs(&bf16.decide(&req, "bf16")?);
        let p_q8 = response_probs(&q8.decide(&req, "q8")?);
        let p_q4 = response_probs(&q4.decide(&req, "q4")?);

        for i in 0..3 {
            assert!(p_q8[i].iter().all(|x| x.is_finite()));
            assert!(p_q4[i].iter().all(|x| x.is_finite()));
            assert!(
                max_diff_f64(&p_bf16[i], &p_q8[i]) < 0.05,
                "Q8 drifted too far from BF16 at q={i}: {:?} vs {:?}",
                p_bf16[i],
                p_q8[i]
            );
        }
        Ok(())
    }

    #[test]
    fn m11_base_quant_mode_q8_and_q4_group_sizes_32_64_128_matrix() -> TestResult {
        let req = single_choice_request("tenant_b billing refund");
        for gs in [32_u32, 64, 128] {
            for mode in [
                BaseQuantMode::Q8 { group_size: gs },
                BaseQuantMode::Q4 { group_size: gs },
            ] {
                let model =
                    StrandsDeciderModel::load_with_quant(shared_metal(), shared_ckpt_dir(), mode)?;
                let probs = extract_answer_probs(&model.decide(&req, "q")?.answers.0[0].1);
                assert_eq!(probs.len(), 3);
                let sum: f64 = probs.iter().sum();
                assert!((sum - 1.0).abs() < 1e-3, "mode={mode:?} prob sum={sum}");
            }
        }
        Ok(())
    }

    #[test]
    fn m12_twenty_cycle_engine_load_decide_clear_drop_zero_leak_lifecycle() -> TestResult {
        let dev = shared_metal();
        let dir = shared_ckpt_dir();
        let req = multi_question_request("tenant_a billing urgent");
        let mut first_probs: Option<Vec<f64>> = None;
        let mut after_cycle_1_bytes = 0_usize;

        for cycle in 0..20_usize {
            let req_c = req.clone();
            let probs = dev.with_autoreleasepool(|| -> Result<Vec<f64>, String> {
                let model =
                    StrandsDeciderModel::load(Arc::clone(&dev), dir).map_err(|e| e.to_string())?;
                let r1 = model.decide(&req_c, "m").map_err(|e| e.to_string())?;
                assert!(!r1.usage.state_cache_hit);
                let r2 = model.decide(&req_c, "m").map_err(|e| e.to_string())?;
                assert!(r2.usage.state_cache_hit);
                let p = extract_answer_probs(&r2.answers.0[1].1);
                model.clear_state_kv_cache();
                drop(model);
                Ok(p)
            })?;
            if cycle == 0 {
                first_probs = Some(probs);
                after_cycle_1_bytes = dev.current_allocated_bytes();
            } else if let Some(ref f) = first_probs {
                assert!(max_diff_f64(f, &probs) < 1e-6);
            }
        }
        let after_cycle_20_bytes = dev.current_allocated_bytes();
        assert!(
            after_cycle_20_bytes <= after_cycle_1_bytes.saturating_add(24 * 1024 * 1024),
            "possible Metal leak across 20 cycles: c1={after_cycle_1_bytes}B \
             c20={after_cycle_20_bytes}B"
        );
        Ok(())
    }

    #[test]
    fn m13_rl_trainer_gpu_fixed_seed_determinism_and_kl_guard() -> TestResult {
        let run = || -> Result<(f64, f64, Vec<f32>), Box<dyn std::error::Error>> {
            let model = load_fresh_arc_model()?;
            let ex =
                LoraExample::from_request(&model, &single_choice_request("tenant_a billing"), 1)?;
            let lora = LoraTrainer::new(Arc::clone(&model), small_lora_config(55))?;
            let mut rl = RlTrainer::new(
                lora,
                RlConfig {
                    group_size: 4,
                    kl_coef: 0.1,
                    advantage_mode: AdvantageMode::Rloo,
                    seed: 9001,
                    ..RlConfig::default()
                },
            )?;
            let refs = rl.precompute_ref_logprobs(std::slice::from_ref(&ex))?;
            let ref_slices: Vec<&[f32]> = refs.iter().map(Vec::as_slice).collect();
            let (mut last_loss, mut last_kl) = (0.0, 0.0);
            for _ in 0..3 {
                let stats = rl.step_batch(&[&ex], Some(&ref_slices), 5e-3, |_bi, action| {
                    if action == 1 { 1.0 } else { 0.0 }
                })?;
                last_loss = stats.mean_loss;
                last_kl = stats.mean_kl;
                assert!(stats.mean_kl >= -1e-6);
            }
            Ok((
                last_loss,
                last_kl,
                rl.trainer_mut().forward_example(&ex)?.raw_logits,
            ))
        };

        let (l1, k1, z1) = run()?;
        let (l2, k2, z2) = run()?;
        assert!(
            (l1 - l2).abs() < 1e-4,
            "RL GPU determinism loss: {l1} vs {l2}"
        );
        assert!(
            (k1 - k2).abs() < 1e-4,
            "RL GPU determinism kl: {k1} vs {k2}"
        );
        assert!(
            max_diff_f32(&z1, &z2) < 1e-3,
            "RL GPU determinism logits drifted"
        );
        Ok(())
    }

    #[test]
    fn m14_rl_trainer_gpu_exact_expected_reward_improves_expected_reward() -> TestResult {
        let model = load_fresh_arc_model()?;
        let ex =
            LoraExample::from_request(&model, &single_choice_request("tenant_b refund urgent"), 2)?;
        let lora = LoraTrainer::new(Arc::clone(&model), small_lora_config(77))?;
        let mut rl = RlTrainer::new(
            lora,
            RlConfig {
                kl_coef: 0.01,
                entropy_coef: 0.0,
                ..RlConfig::default()
            },
        )?;
        let refs = rl.precompute_ref_logprobs(std::slice::from_ref(&ex))?;
        let ref_slices: Vec<&[f32]> = refs.iter().map(Vec::as_slice).collect();

        let (mut first_reward, mut last_reward) = (0.0, 0.0);
        for step in 0..6 {
            let stats = rl.step_batch_exact(&[&ex], Some(&ref_slices), 1.5e-2, |_bi, _n| {
                vec![-1.0, 0.0, 2.0]
            })?;
            assert!(stats.mean_kl >= -1e-6 && stats.mean_entropy >= -1e-6);
            if step == 0 {
                first_reward = stats.mean_reward;
            }
            last_reward = stats.mean_reward;
        }
        assert!(
            last_reward > first_reward,
            "exact RL should raise expected reward: {first_reward} -> {last_reward}"
        );
        Ok(())
    }

    #[test]
    fn m15_trained_head_override_partial_questions_preserves_zero_shot_on_others() -> TestResult {
        let model = shared_bf16_model();
        let req = multi_question_request("tenant_a billing urgent");
        let zero_shot = model.decide(&req, "m")?;
        let feats = model.extract_features(&req)?;
        let q_feat = &feats[1];

        let train_examples: Vec<HeadExample> = (0..18)
            .map(|i| HeadExample {
                hidden: q_feat.hidden.clone(),
                capped_logits: q_feat.capped_logits.clone(),
                target: HeadTarget::Class(if i % 3 == 0 { 0 } else { 2 }),
            })
            .collect();
        let mut hcfg = HeadTrainConfig::default_for(
            QuestionKind::Choice,
            q_feat.options.clone(),
            q_feat.base_temperature,
        );
        hcfg.candidates = vec![HeadArch::LinearResidual];
        hcfg.lrs = vec![1e-2];
        hcfg.max_epochs = 15;
        let (head, _) = fit_head("queue", &train_examples, Some(&train_examples[..6]), &hcfg)?;

        let mut heads = HashMap::new();
        heads.insert("queue".to_owned(), head);
        let overridden = model.decide_with_heads(&req, "m", &heads)?;

        assert_eq!(
            extract_answer_probs(&zero_shot.answers.0[0].1),
            extract_answer_probs(&overridden.answers.0[0].1)
        );
        assert_eq!(
            extract_answer_probs(&zero_shot.answers.0[2].1),
            extract_answer_probs(&overridden.answers.0[2].1)
        );
        assert_eq!(overridden.answers.len(), 3);
        Ok(())
    }

    #[test]
    fn m16_lora_export_peft_rejects_bad_adapter_config_rank_zero_and_bad_alpha() -> TestResult {
        let model = load_fresh_arc_model()?;
        let trainer = LoraTrainer::new(Arc::clone(&model), small_lora_config(19))?;
        let dir = tempfile::tempdir()?;
        trainer.export_peft(dir.path(), "sha-bad-cfg")?;
        let orig_cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
            dir.path().join("adapter_config.json"),
        )?)?;

        for bad in [
            json!({ "r": 0, "lora_alpha": 8.0 }),
            json!({ "r": 5000, "lora_alpha": 8.0 }),
            json!({ "r": 4, "lora_alpha": 0.0 }),
            json!({ "r": 4, "lora_alpha": -4.0 }),
            json!({ "lora_alpha": 8.0 }),
        ] {
            std::fs::write(dir.path().join("adapter_config.json"), bad.to_string())?;
            assert!(matches!(
                model.apply_peft_adapter(dir.path()),
                Err(StrandsDeciderError::Config(_))
            ));
        }

        std::fs::write(dir.path().join("adapter_config.json"), orig_cfg.to_string())?;
        assert!(model.apply_peft_adapter(dir.path())? > 0);
        Ok(())
    }

    #[test]
    fn m17_lora_8bit_adamw_and_lora_plus_b_lr_ratio_training_convergence() -> TestResult {
        let model = load_fresh_arc_model()?;
        let ex = LoraExample::from_request(
            &model,
            &single_choice_request("tenant_a billing urgent"),
            0,
        )?;
        let cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: vec![LoraTarget::QProj, LoraTarget::OProj, LoraTarget::GateProj],
            layer_range: Some((0, 2)),
            seed: 314,
            optimizer_8bit: true,
            lora_plus_b_lr_ratio: 4.0,
            ..LoraConfig::default()
        };
        let mut trainer = LoraTrainer::new(Arc::clone(&model), cfg.clone())?;
        assert!(trainer.trainer_memory_bytes() > 0);
        assert!(trainer.trainable_param_count() > 0);

        let initial = trainer.forward_example(&ex)?;
        let _ = train_lora_steps(&mut trainer, &ex, 6, 1.5e-2)?;
        let after = trainer.forward_example(&ex)?;
        assert!(
            after.nll < initial.nll,
            "8-bit AdamW + LoRA+ should decrease nll: {} -> {}",
            initial.nll,
            after.nll
        );

        let dir = tempfile::tempdir()?;
        trainer.export_peft(dir.path(), "sha-8bit")?;
        let mut reloaded = LoraTrainer::new(Arc::clone(&model), cfg)?;
        reloaded.load_peft(dir.path())?;
        let check = reloaded.forward_example(&ex)?;
        assert!(max_diff_f32(&after.raw_logits, &check.raw_logits) < 1e-3);
        Ok(())
    }
}
