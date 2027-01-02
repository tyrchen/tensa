//! Strictly orthogonal end-to-end integration tests for `strands-decider` (Domain D21 of VP-50).
//!
//! Covers System-One request & schema validation (`noul`, `choice`, `score`), 255 answer codes
//! table, checkpoint config validation, `strands-chat` prompt rendering & control-token injection
//! defense, multimodal image preparation, BF16 readout & temperature-scaled softmax calibration,
//! deterministic tie-breaking & confidence metrics, frozen-backbone residual head training &
//! BLAKE3-verified bundle persistence, LoRA config metadata, and GRPO/RLOO/exact expected-reward
//! analytical gradient verification against central finite differences.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

mod common;

use std::collections::HashSet;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STD};
use common::{
    TestResult,
    config::{encode_solid_png_b64, load_minimal_config, make_wordlevel_tokenizer},
    fixtures::{
        choice_spec, decide_req, head_train_cfg, ordered_questions, rendered_choice, rendered_noul,
        separable_examples,
    },
    grpo_eval, ref_log_probs_f32, tamper_last_byte,
};
use half::bf16;
use serde_json::json;
use tensa_strands_decider::{
    AdvantageMode, CriteriaValue, DecideRequest, DecideResponse, DecideUsage, DecisionAnswer,
    HeadArch, HeadExample, HeadInit, HeadTarget, LoraConfig, LoraTarget, OrderedMap, QuestionKind,
    QuestionSpec, TrainedHead,
    codes::{
        BOS_TOKEN_ID, CODE_TOKEN_IDS, CODES, IMAGE_CLOSE_TOKEN_ID, IMAGE_OPEN_TOKEN_ID,
        IMAGE_SOFT_TOKEN_ID, MAX_CODES, TURN_CLOSE_TOKEN_ID, TURN_OPEN_TOKEN_ID,
    },
    compute_metrics, decode_and_prepare_image, derive_confidence, derive_score_confidence,
    evaluate_zero_shot, exact_expected_reward_loss_and_grad, fit_head, format_answer,
    grpo_loss_and_grad,
    prompt::RenderedQuestion,
    readout::{code_probabilities, readout_logits_bf16},
    render_content, render_request,
    rl_train::{compute_advantages, policy_log_probs_f64},
};

// ============================================================================
// 1. Decision Request Schema, Codes, Config & Prompt Rendering (7 tests)
// ============================================================================

#[test]
fn e2e_request_schema_type_inference_and_ordered_map_roundtrip() -> TestResult {
    let raw = r#"{
        "state": "Customer requested refund for duplicate charge.",
        "questions": {
            "q_noul_default": { "instructions": "Is this urgent?" },
            "q_noul_explicit": {
                "instructions": "Is payment duplicated?",
                "criteria": { "false": "single charge", "true": "duplicate charge" }
            },
            "q_choice": {
                "instructions": "Route ticket",
                "criteria": { "zeta": "Z team", "alpha": "A team", "mid": null }
            },
            "q_score": {
                "instructions": "Severity level",
                "criteria": ["low", "medium", "high"]
            }
        }
    }"#;
    let req: DecideRequest = serde_json::from_str(raw)?;
    let q_names: Vec<&str> = req.questions.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        q_names,
        vec!["q_noul_default", "q_noul_explicit", "q_choice", "q_score"]
    );

    let n0 = req.questions.0[0].1.normalise("q_noul_default")?;
    assert_eq!(n0.kind, QuestionKind::Noul);
    assert_eq!(n0.options, vec!["false", "true"]);

    let n1 = req.questions.0[1].1.normalise("q_noul_explicit")?;
    assert_eq!(n1.kind, QuestionKind::Noul);
    assert_eq!(n1.criteria[1], Some(json!("duplicate charge")));

    let n2 = req.questions.0[2].1.normalise("q_choice")?;
    assert_eq!(n2.kind, QuestionKind::Choice);
    assert_eq!(n2.options, vec!["zeta", "alpha", "mid"]);

    let n3 = req.questions.0[3].1.normalise("q_score")?;
    assert_eq!(n3.kind, QuestionKind::Score);
    assert_eq!(n3.options, vec!["0", "1", "2"]);

    let reparsed: DecideRequest = serde_json::from_str(&serde_json::to_string(&req)?)?;
    let re_names: Vec<&str> = reparsed.questions.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(re_names, q_names);
    Ok(())
}

#[test]
fn e2e_request_schema_rejects_invalid_option_counts_and_mismatched_criteria() {
    assert!(
        QuestionSpec::choice("empty", Vec::<(String, Option<String>)>::new())
            .normalise("c0")
            .is_err()
    );
    assert!(
        QuestionSpec::choice("one", vec![("only".into(), None)])
            .normalise("c1")
            .is_err()
    );
    let too_many: Vec<(String, Option<String>)> =
        (0..256).map(|i| (format!("opt_{i}"), None)).collect();
    assert!(
        QuestionSpec::choice("256", too_many)
            .normalise("c256")
            .is_err()
    );

    assert!(
        QuestionSpec::score("one", vec!["only".into()])
            .normalise("s1")
            .is_err()
    );
    let eleven: Vec<String> = (0..11).map(|i| format!("level {i}")).collect();
    assert!(
        QuestionSpec::score("eleven", eleven)
            .normalise("s11")
            .is_err()
    );

    let mut bad_noul_map = OrderedMap::new();
    bad_noul_map.push("maybe", Some(json!("invalid")));
    for (name, kind, criteria) in [
        (
            "n_bad",
            QuestionKind::Noul,
            CriteriaValue::Map(bad_noul_map),
        ),
        (
            "n_list",
            QuestionKind::Noul,
            CriteriaValue::List(vec!["a".into(), "b".into()]),
        ),
        (
            "c_list",
            QuestionKind::Choice,
            CriteriaValue::List(vec!["a".into(), "b".into()]),
        ),
    ] {
        let spec = QuestionSpec {
            kind: Some(kind),
            instructions: json!("check"),
            criteria: Some(criteria),
        };
        assert!(spec.normalise(name).is_err());
    }
}

#[test]
fn e2e_codes_table_invariants_255_unique_no_gz() {
    assert_eq!(CODES.len(), MAX_CODES);
    assert_eq!(CODE_TOKEN_IDS.len(), MAX_CODES);
    assert_eq!(CODES[0], "A");
    assert_eq!(CODES[MAX_CODES - 1], "IV");
    assert!(!CODES.contains(&"GZ"), "GZ must remain omitted");

    let unique_codes: HashSet<&str> = CODES.iter().copied().collect();
    let unique_ids: HashSet<u32> = CODE_TOKEN_IDS.iter().copied().collect();
    assert_eq!(unique_codes.len(), MAX_CODES);
    assert_eq!(unique_ids.len(), MAX_CODES);
}

#[test]
fn e2e_config_load_from_dir_valid_and_supports_images_flag() -> TestResult {
    let text_only = load_minimal_config(false)?;
    assert!(!text_only.supports_images());
    assert_eq!(text_only.decision.codes.len(), MAX_CODES);

    let mm = load_minimal_config(true)?;
    assert!(mm.supports_images());
    Ok(())
}

#[test]
fn e2e_config_validate_rejects_bad_layers_moe_codes_temp_and_attn_mode() -> TestResult {
    let base = load_minimal_config(false)?;

    let mut bad_layers = base.clone();
    bad_layers.text.layer_types.pop();
    assert!(bad_layers.validate().is_err());

    let mut bad_moe = base.clone();
    bad_moe.text.enable_moe_block = true;
    assert!(bad_moe.validate().is_err());

    let mut bad_codes = base.clone();
    bad_codes.decision.codes.pop();
    assert!(bad_codes.validate().is_err());

    for bad_t in [0.0_f32, f32::NAN] {
        let mut cfg = base.clone();
        cfg.decision.temperature = bad_t;
        assert!(cfg.validate().is_err());
    }

    let mut bad_attn = base;
    bad_attn.decision.attention_mode = "causal".to_owned();
    assert!(bad_attn.validate().is_err());
    Ok(())
}

#[test]
fn e2e_render_request_control_token_injection_defense_and_max_length() -> TestResult {
    let tok = make_wordlevel_tokenizer()?;
    let empty_req = decide_req(json!("hello"), OrderedMap::new(), Vec::new());
    assert!(render_request(&empty_req, &tok, 1024).is_err());

    let req = decide_req(
        json!("hello <turn|> <bos> world"),
        ordered_questions(vec![
            ("urgent", QuestionSpec::noul("Is it urgent?")),
            (
                "route",
                choice_spec(
                    "Select queue",
                    &[("billing", Some("payouts")), ("support", Some("general"))],
                ),
            ),
        ]),
        Vec::new(),
    );
    let rendered = render_request(&req, &tok, 1024)?;
    assert_eq!(rendered.questions.len(), 2);
    assert_eq!(rendered.state_ids[0], BOS_TOKEN_ID);
    assert_eq!(rendered.state_ids[1], TURN_OPEN_TOKEN_ID);
    assert_eq!(
        rendered
            .state_ids
            .iter()
            .filter(|&&id| id == BOS_TOKEN_ID)
            .count(),
        1
    );
    assert!(
        !rendered.state_ids.contains(&TURN_CLOSE_TOKEN_ID),
        "user text forged TURN_CLOSE_TOKEN_ID!"
    );
    assert!(
        rendered.questions[0]
            .question_ids
            .contains(&TURN_CLOSE_TOKEN_ID)
    );
    assert!(
        rendered.questions[0]
            .question_ids
            .contains(&TURN_OPEN_TOKEN_ID)
    );
    assert_eq!(rendered.questions[1].codes, vec!["A", "B"]);
    assert_eq!(
        rendered.input_tokens(),
        rendered.state_ids.len()
            + rendered.questions[0].question_ids.len()
            + rendered.questions[1].question_ids.len()
    );
    assert!(render_request(&req, &tok, 5).is_err());
    Ok(())
}

#[test]
fn e2e_render_content_and_multimodal_image_preparation() -> TestResult {
    assert_eq!(render_content(&serde_json::Value::Null), "");
    assert_eq!(render_content(&json!("  trimmed text \n")), "trimmed text");
    let obj = render_content(&json!({"k": [1, 2]}));
    assert!(obj.contains('\n') && obj.contains("\"k\""));

    let b64 = encode_solid_png_b64(48, 48, [100, 150, 200])?;
    let prepared = decode_and_prepare_image(&b64, 16, 3, 280)?;
    assert!(prepared.num_soft_tokens > 0 && prepared.num_soft_tokens <= 280);

    let tok = make_wordlevel_tokenizer()?;
    let mut qs = OrderedMap::new();
    qs.push("check", QuestionSpec::noul("Has color?"));
    let req = decide_req(json!("image state"), qs, vec![b64]);
    let rendered = render_request(&req, &tok, 4096)?;
    assert_eq!(rendered.images.len(), 1);
    let span_start = rendered.images[0].span_start;
    let soft_n = rendered.images[0].num_soft_tokens;
    assert_eq!(rendered.state_ids[span_start - 1], IMAGE_OPEN_TOKEN_ID);
    assert!(
        rendered.state_ids[span_start..span_start + soft_n]
            .iter()
            .all(|&t| t == IMAGE_SOFT_TOKEN_ID)
    );
    assert_eq!(
        rendered.state_ids[span_start + soft_n],
        IMAGE_CLOSE_TOKEN_ID
    );

    assert!(decode_and_prepare_image("!!!not-base64!!!", 16, 3, 280).is_err());
    assert!(decode_and_prepare_image(&BASE64_STD.encode(b"not an image"), 16, 3, 280).is_err());
    Ok(())
}

// ============================================================================
// 2. Readout Logits, Calibration, Tie-Breaking & Formatting (6 tests)
// ============================================================================

#[test]
fn e2e_readout_logits_bf16_matches_f64_reference_and_is_deterministic() {
    let dim = 16usize;
    let weights: Vec<bf16> = (0..(MAX_CODES * dim))
        .map(|i| bf16::from_f32(((i as f32) * 0.037).sin() * 0.5))
        .collect();
    let hidden: Vec<bf16> = (0..dim)
        .map(|i| bf16::from_f32(((i as f32) * 0.21).cos() * 0.8))
        .collect();

    let l1 = readout_logits_bf16(&weights, &hidden, dim);
    let l2 = readout_logits_bf16(&weights, &hidden, dim);
    assert_eq!(l1.len(), MAX_CODES);
    assert_eq!(l1, l2);

    for row in 0..MAX_CODES {
        let mut acc = 0.0_f64;
        for c in 0..dim {
            acc += f64::from(weights[row * dim + c].to_f32()) * f64::from(hidden[c].to_f32());
        }
        let expected = bf16::from_f32(acc as f32).to_f32();
        assert_eq!(l1[row].to_bits(), expected.to_bits());
    }
}

#[test]
fn e2e_code_probabilities_softmax_sum_monotonicity_and_softcap_saturation() {
    assert!(code_probabilities(&[], 30.0, 1.0).is_empty());

    let logits = [-3.0_f32, -0.5, 0.2, 1.7, 4.5];
    let probs = code_probabilities(&logits, 30.0, 1.2);
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    assert!(probs.windows(2).all(|w| w[0] < w[1]));

    let extreme = code_probabilities(&[-10_000.0, 0.0, 10_000.0], 30.0, 1.5);
    assert!(extreme.iter().all(|p| p.is_finite() && *p >= 0.0));
    assert!((extreme.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    assert!(extreme[2] > 0.999);
}

#[test]
fn e2e_code_probabilities_temperature_scaling_entropy_monotonicity() {
    let logits = [2.5_f32, 1.0, 0.0, -1.0];
    let entropy = |p: &[f64]| -> f64 {
        -p.iter()
            .filter(|&&x| x > 0.0)
            .map(|&x| x * x.ln())
            .sum::<f64>()
    };
    let p_cold = code_probabilities(&logits, 30.0, 0.5);
    let p_mid = code_probabilities(&logits, 30.0, 1.0);
    let p_hot = code_probabilities(&logits, 30.0, 3.0);

    assert!(p_cold[0] > p_mid[0] && p_mid[0] > p_hot[0]);
    assert!(entropy(&p_cold) < entropy(&p_mid) && entropy(&p_mid) < entropy(&p_hot));
}

#[test]
fn e2e_format_answer_noul_choice_score_and_deterministic_tie_breaking() {
    let rq_noul = rendered_noul("flag", "no", "yes");
    match format_answer(&rq_noul, &[0.23456, 0.76544]) {
        DecisionAnswer::Noul { noul } => assert!((noul - 0.7654).abs() < 1e-6),
        other => panic!("expected Noul, got {other:?}"),
    }

    let rq_choice = rendered_choice(
        "tier",
        vec!["A", "B", "C"],
        &["first", "second", "third"],
        &["d1", "d2", "d3"],
    );
    match format_answer(&rq_choice, &[0.4, 0.4, 0.2]) {
        DecisionAnswer::Choice {
            choice,
            probabilities,
            confidence,
        } => {
            assert_eq!(choice, "first");
            assert_eq!(probabilities.len(), 3);
            assert!((confidence - 0.1).abs() < 1e-4);
        }
        other => panic!("expected Choice, got {other:?}"),
    }

    let rq_score = RenderedQuestion {
        name: "quality".into(),
        kind: QuestionKind::Score,
        question_ids: vec![],
        codes: vec!["A", "B", "C", "D"],
        options: vec!["0".into(), "1".into(), "2".into(), "3".into()],
        descriptions: vec!["poor".into(), "fair".into(), "good".into(), "great".into()],
    };
    match format_answer(&rq_score, &[0.0, 0.2, 0.8, 0.0]) {
        DecisionAnswer::Score {
            score,
            legend,
            probabilities,
            confidence,
        } => {
            assert!((score - 1.8).abs() < 1e-4);
            assert_eq!(legend.len(), 4);
            assert_eq!(probabilities.len(), 4);
            assert!(confidence > 0.7 && confidence <= 1.0);
        }
        other => panic!("expected Score, got {other:?}"),
    }
}

#[test]
fn e2e_derive_confidence_and_score_confidence_boundary_cases() {
    assert!((derive_confidence(&[1.0]) - 1.0).abs() < 1e-12);
    assert!((derive_confidence(&[0.5, 0.5]) - 0.0).abs() < 1e-12);
    assert!((derive_confidence(&[0.0, 0.0, 1.0]) - 1.0).abs() < 1e-12);

    assert!((derive_score_confidence(&[1.0], 0.0) - 1.0).abs() < 1e-12);
    assert!((derive_score_confidence(&[0.0, 0.0, 0.0], 0.0) - 0.0).abs() < 1e-12);
    assert!((derive_score_confidence(&[0.5, 0.0, 0.0, 0.0, 0.5], 0.0) - 0.0).abs() < 1e-12);
    assert!((derive_score_confidence(&[0.0, 1.0], 1.0) - 1.0).abs() < 1e-12);
}

#[test]
fn e2e_decide_response_json_roundtrip_and_usage_cache_hit_flag() -> TestResult {
    let mut answers = OrderedMap::new();
    answers.push("ok", DecisionAnswer::Noul { noul: 0.9123 });
    let resp = DecideResponse {
        model: "gemma4-e2b-decider".to_owned(),
        answers,
        usage: DecideUsage {
            state_tokens: 120,
            question_tokens: 30,
            total_tokens: 150,
            latency_ms: 4.2,
            state_cache_hit: false,
        },
    };
    let wire = serde_json::to_string(&resp)?;
    assert!(
        !wire.contains("state_cache_hit"),
        "false flag should be omitted"
    );
    let decoded: DecideResponse = serde_json::from_str(&wire)?;
    assert_eq!(decoded.model, resp.model);
    assert!(!decoded.usage.state_cache_hit);
    assert_eq!(decoded.usage.total_tokens, 150);
    Ok(())
}

// ============================================================================
// 3. Frozen-Backbone Residual Head Training, Calibration & Bundles (6 tests)
// ============================================================================

#[test]
fn e2e_fit_head_choice_beats_zero_shot_and_is_deterministic() -> TestResult {
    let train = separable_examples(20, 16, 4, 0.05, false);
    let select = separable_examples(8, 16, 4, 0.05, false);
    let mut cfg = head_train_cfg(
        QuestionKind::Choice,
        &["a", "b", "c", "d"],
        1.0,
        vec![
            HeadArch::TempOnly,
            HeadArch::LinearResidual,
            HeadArch::MlpResidual {
                hidden_dim: 16,
                dropout: 0.0,
                init: HeadInit::Residual,
            },
        ],
        25,
    );
    cfg.patience = 8;
    cfg.seed = 2026;

    let (head1, rep1) = fit_head("route", &train, Some(&select), &cfg)?;
    let (head2, rep2) = fit_head("route", &train, Some(&select), &cfg)?;

    assert_eq!(rep1.best_arch, rep2.best_arch);
    assert_eq!(rep1.best_epoch, rep2.best_epoch);
    assert!((rep1.fitted_temperature - rep2.fitted_temperature).abs() < 1e-6);

    let zs = rep1.zero_shot_select_loss.ok_or("missing zero-shot loss")?;
    let best = rep1.best_select_loss.ok_or("missing best loss")?;
    assert!(
        best <= zs + 1e-6,
        "best={best} regressed over zero-shot={zs}"
    );

    let metrics = head1.evaluate(&select)?;
    assert!(
        metrics.accuracy >= 0.95,
        "expected high accuracy on separable data, got {}",
        metrics.accuracy
    );
    assert_eq!(
        head1.predict_probs(&select[0].hidden, &select[0].capped_logits)?,
        head2.predict_probs(&select[0].hidden, &select[0].capped_logits)?
    );
    Ok(())
}

#[test]
fn e2e_fit_head_noul_and_score_end_to_end() -> TestResult {
    let noul_ex: Vec<HeadExample> = (0..24)
        .map(|i| {
            let pos = i % 2 == 1;
            let hidden = (0..8)
                .map(|d| {
                    let sign = if (d % 2 == 0) == pos { 1.5 } else { -1.5 };
                    sign + ((i * 7 + d * 3) % 5) as f32 * 0.02
                })
                .collect();
            HeadExample {
                hidden,
                capped_logits: vec![0.0, 0.0],
                target: HeadTarget::Noul(if pos { 1.0 } else { 0.0 }),
            }
        })
        .collect();
    let noul_cfg = head_train_cfg(
        QuestionKind::Noul,
        &["false", "true"],
        1.0,
        vec![HeadArch::LinearResidual],
        20,
    );
    let (noul_head, _) = fit_head("is_valid", &noul_ex, Some(&noul_ex[..8]), &noul_cfg)?;
    let p = noul_head.predict_probs(&noul_ex[1].hidden, &noul_ex[1].capped_logits)?;
    assert_eq!(p.len(), 2);
    assert!((p[0] + p[1] - 1.0).abs() < 1e-6);
    assert!(p[1] > 0.7, "expected high P(true), got {p:?}");

    let score_ex = separable_examples(10, 12, 3, 0.05, false);
    let score_cfg = head_train_cfg(
        QuestionKind::Score,
        &["0", "1", "2"],
        1.0,
        vec![HeadArch::LinearResidual],
        20,
    );
    let (score_head, _) = fit_head("severity", &score_ex, Some(&score_ex[..9]), &score_cfg)?;
    let sm = score_head.evaluate(&score_ex)?;
    assert!(sm.accuracy >= 0.9);
    assert!(sm.nll.is_finite() && sm.brier.is_finite() && (0.0..=1.0).contains(&sm.ece));
    Ok(())
}

#[test]
fn e2e_trained_head_save_load_bundle_roundtrip_and_blake3_integrity() -> TestResult {
    let data = separable_examples(12, 12, 3, 0.05, false);
    let cfg = head_train_cfg(
        QuestionKind::Choice,
        &["x", "y", "z"],
        1.0,
        vec![HeadArch::MlpResidual {
            hidden_dim: 12,
            dropout: 0.0,
            init: HeadInit::Residual,
        }],
        15,
    );
    let (mut head, _) = fit_head("classifier", &data, Some(&data[..9]), &cfg)?;
    head.prompt_sha256 = Some("deadbeef12345678".to_owned());

    let dir = tempfile::tempdir()?;
    let bundle_dir = dir.path().join("head_bundle");
    head.save_bundle(&bundle_dir)?;

    let loaded = TrainedHead::load_bundle(&bundle_dir, Some("deadbeef12345678"))?;
    let p_orig = head.predict_probs(&data[0].hidden, &data[0].capped_logits)?;
    let p_load = loaded.predict_probs(&data[0].hidden, &data[0].capped_logits)?;
    for (a, b) in p_orig.iter().zip(&p_load) {
        assert!((a - b).abs() < 1e-6);
    }

    assert!(TrainedHead::load_bundle(&bundle_dir, Some("wrong_prompt_hash")).is_err());

    tamper_last_byte(&bundle_dir.join("head.safetensors"), 0xFF)?;
    assert!(TrainedHead::load_bundle(&bundle_dir, Some("deadbeef12345678")).is_err());
    Ok(())
}

#[test]
fn e2e_trained_head_rejects_dimension_mismatch_and_empty_eval() -> TestResult {
    let data = separable_examples(6, 8, 2, 0.05, false);
    let cfg = head_train_cfg(
        QuestionKind::Choice,
        &["a", "b"],
        1.0,
        vec![HeadArch::LinearResidual],
        5,
    );
    let (head, _) = fit_head("q", &data, None, &cfg)?;
    assert!(head.predict_probs(&[0.0; 4], &[0.0, 0.0]).is_err());
    assert!(head.predict_probs(&[0.0; 8], &[0.0]).is_err());
    assert!(head.evaluate(&[]).is_err());
    assert!(fit_head("q", &[], None, &cfg).is_err());
    Ok(())
}

#[test]
fn e2e_lora_config_and_target_metadata_serde_roundtrip() -> TestResult {
    let all = LoraTarget::all();
    assert_eq!(all.len(), 7);
    let peft_names: HashSet<&str> = all.iter().map(|t| t.peft_module_name()).collect();
    let subpaths: HashSet<&str> = all.iter().map(|t| t.layer_subpath()).collect();
    assert_eq!(peft_names.len(), 7);
    assert_eq!(subpaths.len(), 7);
    assert_eq!(LoraTarget::QProj.layer_subpath(), "self_attn.q_proj");
    assert_eq!(LoraTarget::DownProj.layer_subpath(), "mlp.down_proj");

    let cfg = LoraConfig {
        rank: 8,
        alpha: 16.0,
        lora_plus_b_lr_ratio: 4.0,
        optimizer_8bit: true,
        layer_range: Some((4, 20)),
        ..LoraConfig::default()
    };
    let back: LoraConfig = serde_json::from_str(&serde_json::to_string(&cfg)?)?;
    assert_eq!(back.rank, 8);
    assert!((back.alpha - 16.0).abs() < 1e-6);
    assert!((back.lora_plus_b_lr_ratio - 4.0).abs() < 1e-6);
    assert!(back.optimizer_8bit);
    assert_eq!(back.layer_range, Some((4, 20)));
    Ok(())
}

#[test]
fn e2e_evaluate_zero_shot_matches_manual_metrics() -> TestResult {
    let examples = vec![
        HeadExample {
            hidden: vec![0.0; 4],
            capped_logits: vec![3.0, 0.5, -1.0],
            target: HeadTarget::Class(0),
        },
        HeadExample {
            hidden: vec![0.0; 4],
            capped_logits: vec![-1.0, 2.5, 0.2],
            target: HeadTarget::Class(1),
        },
        HeadExample {
            hidden: vec![0.0; 4],
            capped_logits: vec![0.1, 0.2, 4.0],
            target: HeadTarget::Class(2),
        },
    ];
    let zs = evaluate_zero_shot(QuestionKind::Choice, 3, 1.5, &examples)?;
    assert_eq!(zs.count, 3);
    assert!((zs.accuracy - 1.0).abs() < 1e-12);
    assert!((zs.macro_f1 - 1.0).abs() < 1e-12);

    let probs_list: Vec<Vec<f64>> = examples
        .iter()
        .map(|ex| {
            let scaled: Vec<f64> = ex
                .capped_logits
                .iter()
                .map(|&z| f64::from(z) / 1.5)
                .collect();
            let max_s = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scaled.iter().map(|&s| (s - max_s).exp()).collect();
            let sum: f64 = exps.iter().sum();
            exps.into_iter().map(|e| e / sum).collect()
        })
        .collect();
    let targets: Vec<HeadTarget> = examples.iter().map(|e| e.target).collect();
    let manual = compute_metrics(QuestionKind::Choice, 3, &probs_list, &targets);
    assert!((zs.nll - manual.nll).abs() < 1e-6);
    assert!((zs.brier - manual.brier).abs() < 1e-6);
    assert!(evaluate_zero_shot(QuestionKind::Choice, 3, 1.0, &[]).is_err());
    Ok(())
}

// ============================================================================
// 4. RL / GRPO / RLOO Analytical Loss & Gradient Invariants (6 tests)
// ============================================================================

#[test]
fn e2e_compute_advantages_grpo_rloo_and_raw_centered_invariants() {
    assert!(compute_advantages(&[], AdvantageMode::Rloo).is_empty());
    assert_eq!(
        compute_advantages(&[5.0], AdvantageMode::GrpoNormalized),
        vec![0.0]
    );
    assert_eq!(
        compute_advantages(&[1.0, 1.0, 1.0, 1.0], AdvantageMode::GrpoNormalized),
        vec![0.0; 4]
    );

    let rewards = [1.0_f32, 0.0, 0.0, -1.0];
    let raw = compute_advantages(&rewards, AdvantageMode::RawCentered);
    let rloo = compute_advantages(&rewards, AdvantageMode::Rloo);
    let grpo = compute_advantages(&rewards, AdvantageMode::GrpoNormalized);

    for advs in [&raw, &rloo, &grpo] {
        let sum: f32 = advs.iter().sum();
        assert!(sum.abs() < 1e-5, "advantages must sum to 0, got {sum}");
    }
    for (&r, &l) in raw.iter().zip(&rloo) {
        assert!((l - r * (4.0 / 3.0)).abs() < 1e-5);
    }
}

#[test]
fn e2e_grpo_loss_and_grad_matches_central_finite_differences() -> TestResult {
    let raw_logits = [1.2_f32, -0.4, 0.7, -1.1];
    let ref_lp = ref_log_probs_f32(&[0.5, 0.1, -0.2, -0.4], 30.0, 1.3)?;
    let (_, old_lp_f64, _) = policy_log_probs_f64(&[1.1, -0.3, 0.6, -1.0], 30.0, 1.3)?;
    let actions = [0usize, 2, 1, 0];
    let old_lp: Vec<f32> = actions.iter().map(|&a| old_lp_f64[a] as f32).collect();
    let advantages = [0.8_f32, -0.3, -0.5, 0.0];

    let eval = |z: &[f32]| {
        grpo_loss_and_grad(
            z,
            &ref_lp,
            &actions,
            &old_lp,
            &advantages,
            30.0,
            1.3,
            0.2,
            0.2,
            0.05,
            0.02,
            1.0,
        )
    };
    let out = eval(&raw_logits)?;
    assert!(out.kl >= 0.0 && out.entropy >= 0.0);

    let eps = 1e-3_f32;
    for i in 0..raw_logits.len() {
        let (mut plus, mut minus) = (raw_logits, raw_logits);
        plus[i] += eps;
        minus[i] -= eps;
        let fd = (eval(&plus)?.total_loss - eval(&minus)?.total_loss) / (2.0 * f64::from(eps));
        assert!(
            (f64::from(out.d_logits_raw[i]) - fd).abs() < 2e-4,
            "grad mismatch at {i}: analytical={} fd={fd}",
            out.d_logits_raw[i]
        );
    }
    Ok(())
}

#[test]
fn e2e_grpo_ppo_clipping_zeroes_active_gradient_beyond_epsilon() -> TestResult {
    let raw_logits = [2.0_f32, 0.0, -1.0];
    let (_, ref_lp_f64, _) = policy_log_probs_f64(&raw_logits, 30.0, 1.0)?;
    let ref_lp: Vec<f32> = ref_lp_f64.iter().map(|&v| v as f32).collect();
    let old_lp = [(ref_lp_f64[0] - 1.5) as f32; 2];

    let out = grpo_eval(
        &raw_logits,
        &ref_lp,
        &[0, 0],
        &old_lp,
        &[1.0, 1.0],
        0.2,
        0.2,
        0.0,
        0.0,
    )?;
    assert!((out.clip_fraction - 1.0).abs() < 1e-12);
    assert!(
        out.d_logits_raw.iter().all(|&g| g.abs() < 1e-7),
        "clipped positive-advantage surrogate must have zero gradient, got {:?}",
        out.d_logits_raw
    );
    Ok(())
}

#[test]
fn e2e_exact_expected_reward_loss_and_grad_matches_finite_differences() -> TestResult {
    let raw_logits = [0.4_f32, 1.1, -0.7, 0.2];
    let ref_lp = ref_log_probs_f32(&[0.0, 0.5, 0.0, -0.3], 30.0, 1.2)?;
    let option_rewards = [1.0_f32, 0.25, -0.5, 0.0];

    let eval = |z: &[f32]| {
        exact_expected_reward_loss_and_grad(z, &ref_lp, &option_rewards, 30.0, 1.2, 0.08, 0.03, 0.5)
    };
    let out = eval(&raw_logits)?;
    assert!((out.clip_fraction - 0.0).abs() < 1e-12);
    assert!((out.mean_ratio - 1.0).abs() < 1e-12);
    assert!(out.kl >= 0.0 && out.entropy >= 0.0);

    let eps = 1e-3_f32;
    for i in 0..raw_logits.len() {
        let (mut plus, mut minus) = (raw_logits, raw_logits);
        plus[i] += eps;
        minus[i] -= eps;
        let fd =
            0.5 * (eval(&plus)?.total_loss - eval(&minus)?.total_loss) / (2.0 * f64::from(eps));
        assert!(
            (f64::from(out.d_logits_raw[i]) - fd).abs() < 2e-4,
            "exact RL grad mismatch at {i}: analytical={} fd={fd}",
            out.d_logits_raw[i]
        );
    }
    Ok(())
}

#[test]
fn e2e_grpo_and_exact_rl_reject_mismatched_lengths_and_oob_actions() {
    assert!(policy_log_probs_f64(&[], 30.0, 1.0).is_err());
    assert!(policy_log_probs_f64(&[1.0, 2.0], 30.0, 0.0).is_err());
    assert!(policy_log_probs_f64(&[1.0, 2.0], 30.0, f32::NAN).is_err());

    type BadGrpoCase<'a> = (&'a [f32], &'a [usize], &'a [f32], &'a [f32]);
    let bad_grpo: &[BadGrpoCase<'_>] = &[
        (&[-0.5], &[0], &[-0.5], &[1.0]), // mismatched ref_log_probs len
        (&[-0.5, -0.5], &[2], &[-0.5], &[1.0]), // OOB action index
        (&[-0.5, -0.5], &[], &[], &[]),   // empty actions
    ];
    for &(rlp, acts, olp, adv) in bad_grpo {
        assert!(grpo_eval(&[1.0, 2.0], rlp, acts, olp, adv, 0.2, 0.2, 0.05, 0.0).is_err());
    }
    assert!(
        exact_expected_reward_loss_and_grad(
            &[1.0, 2.0],
            &[-0.5, -0.5],
            &[1.0],
            30.0,
            1.0,
            0.05,
            0.0,
            1.0
        )
        .is_err()
    );
}

#[test]
fn e2e_rl_kl_divergence_zero_when_policy_matches_reference() -> TestResult {
    let raw_logits = [0.3_f32, -1.2, 1.8, 0.0];
    let ref_lp = ref_log_probs_f32(&raw_logits, 30.0, 1.4)?;
    let out = exact_expected_reward_loss_and_grad(
        &raw_logits,
        &ref_lp,
        &[1.0, 1.0, 1.0, 1.0],
        30.0,
        1.4,
        0.5,
        0.0,
        1.0,
    )?;
    assert!(out.kl.abs() < 1e-6, "expected KL=0, got {}", out.kl);
    assert!(
        out.d_logits_raw.iter().all(|&g| g.abs() < 1e-6),
        "expected zero gradient at stationary reference point, got {:?}",
        out.d_logits_raw
    );
    Ok(())
}
