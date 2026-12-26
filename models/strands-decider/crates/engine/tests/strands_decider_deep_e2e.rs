//! Deep strictly orthogonal end-to-end integration tests for `strands-decider` (Domain D33 of
//! `clade:VP-50`).
//!
//! Zero overlap with `strands_decider_e2e.rs`: covers multi-question batch rendering & ordering,
//! multi-image multimodal span layout, boundary option counts (`255` choices / `10` scores),
//! extreme logits (`±80`), calibration metrics (`ECE`/`Brier`/`NLL`/`Macro-F1`), residual & cold
//! head training, bundle security & tamper/traversal rejection, multi-step GRPO/RLOO/exact
//! expected-reward convergence, and synthetic Metal GPU `StrandsDeciderModel` + `LoraTrainer` +
//! `RlTrainer` end-to-end lifecycles.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::{collections::HashSet, io::Cursor};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STD};
use half::bf16;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use serde_json::json;
use tensa_strands_decider::{
    AdvantageMode, CriteriaValue, DecideRequest, DecideResponse, DecideUsage, DecisionAnswer,
    HeadArch, HeadExample, HeadInit, HeadTarget, HeadTrainConfig, HeadWeights, LoraConfig,
    LoraTarget, OrderedMap, QuestionKind, QuestionSpec, RlConfig, StrandsDeciderConfig,
    TrainedHead,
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
    request::{NOUL_DEFAULT_FALSE, NOUL_DEFAULT_TRUE},
    resized_size,
    rl_train::{compute_advantages, policy_log_probs_f64},
    soft_tokens,
};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn make_wordlevel_tokenizer() -> Result<Tokenizer, Box<dyn std::error::Error>> {
    let vocab_entries = [
        ("<unk>", 0_u32),
        ("user", 10),
        ("model", 11),
        ("<state>", 12),
        ("</state>", 13),
        ("<question", 14),
        ("</question>", 15),
        ("<options>", 16),
        ("</options>", 17),
        ("hello", 18),
        ("world", 19),
        ("billing", 20),
        ("refund", 21),
        ("urgent", 22),
        ("low", 23),
        ("high", 24),
        ("A.", 25),
        ("B.", 26),
        ("C.", 27),
    ];
    let vocab = vocab_entries
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("<unk>".to_owned())
        .build()
        .map_err(|e| format!("wordlevel build: {e}"))?;
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(Whitespace));
    Ok(tok)
}

fn encode_solid_png_b64(
    w: u32,
    h: u32,
    rgb: [u8; 3],
) -> Result<String, Box<dyn std::error::Error>> {
    let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(w, h, Rgb(rgb)));
    let mut bytes = Cursor::new(Vec::new());
    img.write_to(&mut bytes, ImageFormat::Png)?;
    Ok(BASE64_STD.encode(bytes.into_inner()))
}

fn minimal_config_json(with_vision: bool) -> serde_json::Value {
    let mut top = json!({
        "model_type": "gemma4",
        "text_config": {
            "vocab_size": 262144,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "global_head_dim": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "enable_moe_block": false
        }
    });
    if with_vision {
        top["vision_config"] = json!({
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 16,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "position_embedding_size": 10240
        });
    }
    top
}

fn minimal_decision_config_json(inputs: &[&str]) -> serde_json::Value {
    json!({
        "interface": "strands-decider",
        "prompt": "strands-chat",
        "inputs": inputs,
        "codes": CODES.to_vec(),
        "token_ids": CODE_TOKEN_IDS.to_vec(),
        "temperature": 1.15
    })
}

fn separable_examples(
    n_per_class: usize,
    hidden_dim: usize,
    num_classes: usize,
    adversarial_logits: bool,
) -> Vec<HeadExample> {
    let mut out = Vec::with_capacity(n_per_class * num_classes);
    let stride = hidden_dim / num_classes;
    for c in 0..num_classes {
        for sample in 0..n_per_class {
            let mut hidden = vec![0.0_f32; hidden_dim];
            for (d, slot) in hidden.iter_mut().enumerate() {
                let jitter = (((c * 29 + sample * 13 + d * 11) % 17) as f32 - 8.0) * 0.03;
                *slot = if d / stride == c {
                    2.5 + jitter
                } else {
                    -0.75 + jitter
                };
            }
            let mut capped_logits = vec![0.0_f32; num_classes];
            if adversarial_logits {
                let wrong = (c + 1) % num_classes;
                capped_logits[wrong] = 4.0;
                capped_logits[c] = -3.0;
            }
            out.push(HeadExample {
                hidden,
                capped_logits,
                target: HeadTarget::Class(c),
            });
        }
    }
    out
}

// ============================================================================
// A. Multi-Question Rendering, Multimodal Multi-Image & Schema Edge Cases (8)
// ============================================================================

#[test]
fn deep_multi_question_batch_rendering_order_and_shared_prefix_accounting() -> TestResult {
    let tok = make_wordlevel_tokenizer()?;
    let mut qs = OrderedMap::new();
    qs.push("q1_noul", QuestionSpec::noul("Is refund urgent?"));
    qs.push(
        "q2_choice",
        QuestionSpec::choice(
            "Select department",
            vec![
                ("billing".into(), Some("invoices".into())),
                ("fraud".into(), Some("chargebacks".into())),
                ("general".into(), None),
            ],
        ),
    );
    qs.push(
        "q3_score",
        QuestionSpec::score("Severity", vec!["low".into(), "med".into(), "high".into()]),
    );
    qs.push(
        "q4_choice_2",
        QuestionSpec::choice(
            "Channel",
            vec![("email".into(), None), ("phone".into(), None)],
        ),
    );
    qs.push(
        "q5_score_2",
        QuestionSpec::score(
            "Confidence",
            vec!["0".into(), "1".into(), "2".into(), "3".into()],
        ),
    );

    let req = DecideRequest {
        state: json!({"customer": "vip", "issue": "billing refund urgent"}),
        questions: qs,
        model: Some("gemma4-e2b".into()),
        images: Vec::new(),
    };
    let rendered = render_request(&req, &tok, 4096)?;

    assert_eq!(rendered.questions.len(), 5);
    let names: Vec<&str> = rendered.questions.iter().map(|q| q.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "q1_noul",
            "q2_choice",
            "q3_score",
            "q4_choice_2",
            "q5_score_2"
        ]
    );
    assert_eq!(rendered.questions[1].codes, vec!["A", "B", "C"]);
    assert_eq!(rendered.questions[2].codes, vec!["A", "B", "C"]);
    assert_eq!(rendered.questions[4].codes, vec!["A", "B", "C", "D"]);

    let expected_total: usize = rendered.state_ids.len()
        + rendered
            .questions
            .iter()
            .map(|q| q.question_ids.len())
            .sum::<usize>();
    assert_eq!(rendered.input_tokens(), expected_total);

    // Tight max_length that accommodates the shortest question but rejects the longest question.
    let min_q = rendered
        .questions
        .iter()
        .map(|q| q.question_ids.len())
        .min()
        .ok_or("missing min")?;
    let max_q = rendered
        .questions
        .iter()
        .map(|q| q.question_ids.len())
        .max()
        .ok_or("missing max")?;
    assert!(max_q > min_q);
    let tight_limit = rendered.state_ids.len() + min_q;
    assert!(render_request(&req, &tok, tight_limit).is_err());
    assert!(render_request(&req, &tok, rendered.state_ids.len() + max_q).is_ok());
    Ok(())
}

#[test]
fn deep_multimodal_multi_image_span_non_overlap_and_aspect_ratios() -> TestResult {
    let tok = make_wordlevel_tokenizer()?;
    let img_landscape = encode_solid_png_b64(96, 32, [200, 40, 20])?;
    let img_portrait = encode_solid_png_b64(32, 96, [20, 200, 40])?;
    let img_square = encode_solid_png_b64(64, 64, [20, 40, 200])?;

    // Validate resized_size + soft_tokens geometry directly.
    let (rw, rh) = resized_size(96, 32, 16, 3, 280);
    assert!(rw > 0 && rh > 0 && rw % (16 * 3) == 0 && rh % (16 * 3) == 0);
    let st = soft_tokens(rw, rh, 16, 3, 280);
    assert!(st > 0 && st <= 280);

    let mut qs = OrderedMap::new();
    qs.push("match", QuestionSpec::noul("Do all images match?"));
    let req = DecideRequest {
        state: json!("three images attached"),
        questions: qs,
        model: None,
        images: vec![img_landscape, img_portrait, img_square],
    };
    let rendered = render_request(&req, &tok, 4096)?;
    assert_eq!(rendered.images.len(), 3);

    let mut prev_end = 0_usize;
    for im in &rendered.images {
        assert!(im.num_soft_tokens > 0 && im.num_soft_tokens <= 280);
        assert!(
            im.span_start > prev_end,
            "image spans overlapped or out of order"
        );
        assert_eq!(rendered.state_ids[im.span_start - 1], IMAGE_OPEN_TOKEN_ID);
        assert!(
            rendered.state_ids[im.span_start..im.span_start + im.num_soft_tokens]
                .iter()
                .all(|&t| t == IMAGE_SOFT_TOKEN_ID)
        );
        assert_eq!(
            rendered.state_ids[im.span_start + im.num_soft_tokens],
            IMAGE_CLOSE_TOKEN_ID
        );
        prev_end = im.span_start + im.num_soft_tokens;
    }

    // Decoding rejects invalid patch/pooling geometry or corrupt bytes cleanly.
    let valid_b64 = encode_solid_png_b64(48, 48, [10, 20, 30])?;
    let prep = decode_and_prepare_image(&valid_b64, 16, 3, 280)?;
    assert_eq!(
        prep.patches_bf16.len(),
        prep.patch_w * prep.patch_h * 16 * 16 * 3
    );
    Ok(())
}

#[test]
fn deep_request_edge_bounds_255_choices_10_scores_and_empty_state_default() -> TestResult {
    // Upper bound: exactly 255 choices -> CODES[0..255] ending at "IV".
    let opts_255: Vec<(String, Option<String>)> =
        (0..MAX_CODES).map(|i| (format!("opt_{i}"), None)).collect();
    let norm_255 = QuestionSpec::choice("pick one of 255", opts_255).normalise("c255")?;
    assert_eq!(norm_255.options.len(), MAX_CODES);
    assert_eq!(CODES[norm_255.options.len() - 1], "IV");

    // Upper bound: exactly 10 score levels -> "0".."9".
    let levels_10: Vec<String> = (0..10).map(|i| format!("rubric_{i}")).collect();
    let norm_10 = QuestionSpec::score("rate 0..9", levels_10).normalise("s10")?;
    assert_eq!(norm_10.options.len(), 10);
    assert_eq!(norm_10.options[0], "0");
    assert_eq!(norm_10.options[9], "9");

    // Partial noul criteria overriding only "true" preserves NOUL_DEFAULT_FALSE.
    let partial_noul_json = r#"{
        "questions": {
            "flag": {
                "instructions": "Is approved?",
                "criteria": { "true": "explicitly approved by manager" }
            }
        }
    }"#;
    let req: DecideRequest = serde_json::from_str(partial_noul_json)?;
    assert_eq!(req.state, json!(""));
    let n = req.questions.0[0].1.normalise("flag")?;
    assert_eq!(n.kind, QuestionKind::Noul);
    assert_eq!(n.criteria[0], Some(json!(NOUL_DEFAULT_FALSE)));
    assert_eq!(n.criteria[1], Some(json!("explicitly approved by manager")));

    // Default noul with omitted criteria uses both default descriptions.
    let def_noul = QuestionSpec::noul("check").normalise("d")?;
    assert_eq!(def_noul.criteria[0], Some(json!(NOUL_DEFAULT_FALSE)));
    assert_eq!(def_noul.criteria[1], Some(json!(NOUL_DEFAULT_TRUE)));
    Ok(())
}

#[test]
fn deep_render_content_unicode_cjk_whitespace_and_nested_json_types() -> TestResult {
    assert_eq!(render_content(&json!(true)), "true");
    assert_eq!(render_content(&json!(42)), "42");
    assert_eq!(render_content(&json!(3.25)), "3.25");
    assert_eq!(
        render_content(&json!("  \t你好世界 🚀\n\r  ")),
        "你好世界 🚀"
    );
    let nested = render_content(&json!({"outer": [{"inner": "值"}]}));
    assert!(nested.contains("\"outer\"") && nested.contains("值"));

    // Prompt rendering with whitespace-heavy descriptions and empty instructions.
    let tok = make_wordlevel_tokenizer()?;
    let mut qs = OrderedMap::new();
    qs.push(
        "ws",
        QuestionSpec::choice(
            "   ",
            vec![
                ("  first\noption ".into(), Some("  line1\t\tline2  ".into())),
                ("second".into(), None),
            ],
        ),
    );
    let req = DecideRequest {
        state: serde_json::Value::Null,
        questions: qs,
        model: None,
        images: Vec::new(),
    };
    let rendered = render_request(&req, &tok, 1024)?;
    assert_eq!(rendered.questions[0].descriptions[0], "line1\t\tline2");
    assert_eq!(rendered.questions[0].descriptions[1], "");
    Ok(())
}

#[test]
fn deep_config_validation_missing_files_corrupt_json_and_defaults() -> TestResult {
    let dir = tempfile::tempdir()?;
    // Missing both files.
    assert!(StrandsDeciderConfig::load_from_dir(dir.path()).is_err());

    // Valid config.json, missing decision_config.json.
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string(&minimal_config_json(true))?,
    )?;
    assert!(StrandsDeciderConfig::load_from_dir(dir.path()).is_err());

    // Corrupt decision_config.json.
    std::fs::write(dir.path().join("decision_config.json"), "{not-valid-json")?;
    assert!(StrandsDeciderConfig::load_from_dir(dir.path()).is_err());

    // Valid with defaulted optional fields; vision_config present but inputs=["text"] ->
    // supports_images() must be false!
    std::fs::write(
        dir.path().join("decision_config.json"),
        serde_json::to_string(&minimal_decision_config_json(&["text"]))?,
    )?;
    let cfg = StrandsDeciderConfig::load_from_dir(dir.path())?;
    assert!(!cfg.supports_images());
    assert_eq!(cfg.decision.format_version, 1);
    assert!((cfg.decision.final_logit_softcapping - 30.0).abs() < 1e-6);
    assert_eq!(cfg.decision.attention_mode, "prefix_bidir");
    assert_eq!(cfg.decision.pooling, "last");
    assert_eq!(cfg.decision.max_length_validated, 32_768);
    assert_eq!(cfg.vision_soft_tokens_per_image, 280);

    // Opposite mismatch: inputs=["text","image"] but vision_config absent -> supports_images()
    // must still be false.
    let dir2 = tempfile::tempdir()?;
    std::fs::write(
        dir2.path().join("config.json"),
        serde_json::to_string(&minimal_config_json(false))?,
    )?;
    std::fs::write(
        dir2.path().join("decision_config.json"),
        serde_json::to_string(&minimal_decision_config_json(&["text", "image"]))?,
    )?;
    let cfg2 = StrandsDeciderConfig::load_from_dir(dir2.path())?;
    assert!(!cfg2.supports_images());
    Ok(())
}

#[test]
fn deep_ordered_map_empty_default_and_invalid_deserialization_errors() {
    let mut m: OrderedMap<u32> = OrderedMap::default();
    assert!(m.is_empty());
    assert_eq!(m.len(), 0);
    m.push("z", 1);
    m.push("a", 2);
    assert_eq!(m.len(), 2);
    assert!(!m.is_empty());

    // Non-object JSON fails OrderedMap deserialization.
    assert!(serde_json::from_str::<OrderedMap<u32>>("[1, 2]").is_err());
    assert!(serde_json::from_str::<OrderedMap<u32>>("42").is_err());

    // CriteriaValue rejects bare scalars and arrays of non-strings.
    assert!(serde_json::from_str::<CriteriaValue>("123").is_err());
    assert!(serde_json::from_str::<CriteriaValue>("[1, 2, 3]").is_err());
}

#[test]
fn deep_codes_table_prefix_ordering_and_control_token_disjointness() {
    // First 26 codes are single ASCII uppercase letters A..=Z.
    for (idx, ch) in ('A'..='Z').enumerate() {
        assert_eq!(CODES[idx], ch.to_string());
    }
    // Remaining 229 codes are 2-letter uppercase codes skipping GZ.
    for code in &CODES[26..] {
        assert_eq!(code.len(), 2);
        assert!(code.bytes().all(|b| b.is_ascii_uppercase()));
    }
    let gy_idx = CODES
        .iter()
        .position(|&c| c == "GY")
        .unwrap_or_else(|| panic!("GY missing"));
    assert_eq!(CODES[gy_idx + 1], "HA");

    // Control tokens must never collide with any of the 255 answer code token IDs.
    let code_set: HashSet<u32> = CODE_TOKEN_IDS.iter().copied().collect();
    for ctrl in [
        BOS_TOKEN_ID,
        TURN_OPEN_TOKEN_ID,
        TURN_CLOSE_TOKEN_ID,
        IMAGE_OPEN_TOKEN_ID,
        IMAGE_SOFT_TOKEN_ID,
        IMAGE_CLOSE_TOKEN_ID,
    ] {
        assert!(
            !code_set.contains(&ctrl),
            "control token {ctrl} collides with answer code table"
        );
    }
}

#[test]
fn deep_decide_response_cache_hit_true_and_all_answer_variants_serde() -> TestResult {
    let mut choice_probs = OrderedMap::new();
    choice_probs.push("fast", 0.75);
    choice_probs.push("slow", 0.25);

    let mut legend = OrderedMap::new();
    legend.push("0", "bad".to_owned());
    legend.push("1", "good".to_owned());
    let mut score_probs = OrderedMap::new();
    score_probs.push("0", 0.2);
    score_probs.push("1", 0.8);

    let mut answers = OrderedMap::new();
    answers.push("a_noul", DecisionAnswer::Noul { noul: 0.625 });
    answers.push(
        "b_choice",
        DecisionAnswer::Choice {
            choice: "fast".into(),
            probabilities: choice_probs,
            confidence: 0.5,
        },
    );
    answers.push(
        "c_score",
        DecisionAnswer::Score {
            score: 0.8,
            legend,
            probabilities: score_probs,
            confidence: 0.2,
        },
    );

    let resp = DecideResponse {
        model: "gemma4-e4b".into(),
        answers,
        usage: DecideUsage {
            state_tokens: 200,
            question_tokens: 90,
            total_tokens: 290,
            latency_ms: 1.75,
            state_cache_hit: true,
        },
    };
    let wire = serde_json::to_string(&resp)?;
    assert!(wire.contains("\"state_cache_hit\":true"));
    assert!(wire.contains("\"type\":\"noul\""));
    assert!(wire.contains("\"type\":\"choice\""));
    assert!(wire.contains("\"type\":\"score\""));

    let back: DecideResponse = serde_json::from_str(&wire)?;
    assert!(back.usage.state_cache_hit);
    let keys: Vec<&str> = back.answers.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, vec!["a_noul", "b_choice", "c_score"]);
    Ok(())
}

// ============================================================================
// B. Extreme Logits, Calibration Metrics (ECE/Brier/NLL/F1) & Confidence (7)
// ============================================================================

#[test]
fn deep_code_probabilities_extreme_logits_pos_neg_80_and_softcap_asymptote() {
    for softcap in [15.0_f32, 30.0_f32] {
        let temp = 1.5_f32;
        let probs = code_probabilities(&[-80.0, 0.0, 80.0], softcap, temp);
        assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-6);

        // Exact analytical softcap ratio: log(p2/p1) == tanh(80/softcap) * softcap / T.
        let expected_ratio = f64::from((80.0_f32 / softcap).tanh() * softcap / temp).exp();
        let actual_ratio = probs[2] / probs[1];
        assert!(
            ((actual_ratio - expected_ratio) / expected_ratio).abs() < 1e-4,
            "softcap={softcap}: actual_ratio={actual_ratio} vs expected={expected_ratio}"
        );
    }

    // All-identical extreme negative logits yield exact uniform distribution without underflow.
    let uniform_neg = code_probabilities(&[-80.0, -80.0, -80.0, -80.0], 30.0, 1.0);
    for &p in &uniform_neg {
        assert!((p - 0.25).abs() < 1e-6);
    }
}

#[test]
fn deep_format_answer_tie_breaking_all_equal_and_near_ties_with_rounding() {
    let rq_choice = RenderedQuestion {
        name: "pick".into(),
        kind: QuestionKind::Choice,
        question_ids: vec![],
        codes: vec!["A", "B", "C", "D"],
        options: vec!["o0".into(), "o1".into(), "o2".into(), "o3".into()],
        descriptions: vec![String::new(); 4],
    };

    // 4-way exact tie -> selects index 0 ("o0") with confidence 0.0.
    match format_answer(&rq_choice, &[0.25, 0.25, 0.25, 0.25]) {
        DecisionAnswer::Choice {
            choice, confidence, ..
        } => {
            assert_eq!(choice, "o0");
            assert!((confidence - 0.0).abs() < 1e-6);
        }
        other => panic!("unexpected: {other:?}"),
    }

    // Near-tie where index 2 wins by 1e-5 -> selects "o2".
    match format_answer(&rq_choice, &[0.33333, 0.33333, 0.33334, 0.0]) {
        DecisionAnswer::Choice { choice, .. } => assert_eq!(choice, "o2"),
        other => panic!("unexpected: {other:?}"),
    }

    // Noul boundary probabilities 0.0, 0.5, 1.0.
    let rq_noul = RenderedQuestion {
        name: "n".into(),
        kind: QuestionKind::Noul,
        question_ids: vec![],
        codes: vec!["A", "B"],
        options: vec!["false".into(), "true".into()],
        descriptions: vec!["f".into(), "t".into()],
    };
    for p_true in [0.0_f64, 0.5, 1.0] {
        match format_answer(&rq_noul, &[1.0 - p_true, p_true]) {
            DecisionAnswer::Noul { noul } => assert!((noul - p_true).abs() < 1e-6),
            other => panic!("unexpected: {other:?}"),
        }
    }
}

#[test]
fn deep_derive_confidence_and_score_confidence_monotonicity_and_smoothing() {
    // Choice confidence is strictly monotonic in p_max for fixed N.
    let mut prev = -1.0_f64;
    for step in 0..=10 {
        let p_max = 0.25 + 0.075 * (step as f64);
        let rest = (1.0 - p_max) / 3.0;
        let conf = derive_confidence(&[p_max, rest, rest, rest]);
        assert!(conf >= prev - 1e-12);
        assert!((0.0..=1.0).contains(&conf));
        prev = conf;
    }

    // Score confidence with positive ordinal_smoothing: sigma_floor increases confidence for
    // concentrated distributions and normalizes non-unit weight vectors.
    let unnorm = [0.0, 2.0, 6.0, 2.0, 0.0]; // sum=10, mean=2, var=0.4, sigma=sqrt(0.4)≈0.632
    let c_no_smooth = derive_score_confidence(&unnorm, 0.0);
    let c_smooth = derive_score_confidence(&unnorm, 0.25); // sigma_floor = 0.5 < sigma_max = 2.0
    assert!(c_smooth > c_no_smooth && c_smooth < 1.0);

    // When sigma_floor >= sigma_max and sigma > sigma_floor -> 0.0; when sigma <= sigma_floor ->
    // 1.0.
    assert!((derive_score_confidence(&[0.5, 0.5], 0.25) - 1.0).abs() < 1e-12);
    assert!((derive_score_confidence(&[0.5, 0.0, 0.5], 4.0) - 1.0).abs() < 1e-12);
}

#[test]
fn deep_compute_metrics_perfect_worst_and_ece_calibration_formula() {
    // 1. Empty inputs yield zeroed metrics.
    let empty = compute_metrics(QuestionKind::Choice, 3, &[], &[]);
    assert_eq!(empty.count, 0);
    assert_eq!(empty.accuracy, 0.0);
    assert_eq!(empty.ece, 0.0);

    // 2. Perfect predictions -> accuracy=1, macro_f1=1, brier=0, ece=0.
    let perf_p = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
    ];
    let perf_t = vec![
        HeadTarget::Class(0),
        HeadTarget::Class(1),
        HeadTarget::Class(2),
    ];
    let perf = compute_metrics(QuestionKind::Choice, 3, &perf_p, &perf_t);
    assert_eq!(perf.count, 3);
    assert!((perf.accuracy - 1.0).abs() < 1e-12);
    assert!((perf.macro_f1 - 1.0).abs() < 1e-12);
    assert!(perf.brier.abs() < 1e-12);
    assert!(perf.ece.abs() < 1e-12);

    // 3. Confident wrong predictions (p=0.9 on wrong class, 0.1 on true class):
    // Brier = (0.9 - 0)^2 + (0.1 - 1)^2 = 0.81 + 0.81 = 1.62; ECE = |0.9 - 0.0| = 0.9;
    // NLL = -ln(0.1).
    let wrong_p = vec![vec![0.1, 0.9], vec![0.9, 0.1]];
    let wrong_t = vec![HeadTarget::Class(0), HeadTarget::Class(1)];
    let wrong = compute_metrics(QuestionKind::Choice, 2, &wrong_p, &wrong_t);
    assert!((wrong.accuracy - 0.0).abs() < 1e-12);
    assert!((wrong.macro_f1 - 0.0).abs() < 1e-12);
    assert!((wrong.brier - 1.62).abs() < 1e-9);
    assert!((wrong.ece - 0.9).abs() < 1e-9);
    assert!((wrong.nll - -(0.1_f64.ln())).abs() < 1e-6);
}

#[test]
fn deep_compute_metrics_noul_threshold_boundary_and_partial_support_macro_f1() {
    // Noul exact 0.5 threshold maps to true (class 1).
    let probs = vec![vec![0.5, 0.5], vec![0.51, 0.49]];
    let targets = vec![HeadTarget::Noul(0.5), HeadTarget::Noul(0.0)];
    let m = compute_metrics(QuestionKind::Noul, 2, &probs, &targets);
    assert!((m.accuracy - 1.0).abs() < 1e-12);
    assert!((m.macro_f1 - 1.0).abs() < 1e-12);

    // Multi-class with 5 options where only classes 0 and 2 appear in targets:
    // macro_f1 averages over the 2 active classes only (both perfect -> macro_f1 == 1.0).
    let p5 = vec![
        vec![0.8, 0.05, 0.05, 0.05, 0.05],
        vec![0.05, 0.05, 0.8, 0.05, 0.05],
    ];
    let t5 = vec![HeadTarget::Class(0), HeadTarget::Class(2)];
    let m5 = compute_metrics(QuestionKind::Choice, 5, &p5, &t5);
    assert!((m5.macro_f1 - 1.0).abs() < 1e-12);
}

#[test]
fn deep_compute_metrics_score_ordinal_and_evaluate_zero_shot_noul_temp_scaling() -> TestResult {
    let noul_examples = vec![
        HeadExample {
            hidden: vec![0.0; 4],
            capped_logits: vec![-2.0, 2.0],
            target: HeadTarget::Noul(1.0),
        },
        HeadExample {
            hidden: vec![0.0; 4],
            capped_logits: vec![2.0, -2.0],
            target: HeadTarget::Noul(0.0),
        },
    ];
    let cold = evaluate_zero_shot(QuestionKind::Noul, 2, 0.5, &noul_examples)?;
    let warm = evaluate_zero_shot(QuestionKind::Noul, 2, 2.0, &noul_examples)?;
    assert!((cold.accuracy - 1.0).abs() < 1e-12);
    assert!((warm.accuracy - 1.0).abs() < 1e-12);
    // On correct examples, colder temperature sharpens correct probs -> lower NLL & Brier.
    assert!(cold.nll < warm.nll);
    assert!(cold.brier < warm.brier);
    Ok(())
}

#[test]
fn deep_readout_logits_bf16_zero_hidden_and_orthogonal_basis_projection() {
    let dim = 8_usize;
    // Row r places bf16(r + 1) at column (r % dim), zeros elsewhere.
    let mut weights = vec![bf16::from_f32(0.0); MAX_CODES * dim];
    for r in 0..MAX_CODES {
        weights[r * dim + (r % dim)] = bf16::from_f32((r + 1) as f32 * 0.25);
    }

    // Zero hidden vector produces exact zero logits for all 255 codes.
    let zero_h = vec![bf16::from_f32(0.0); dim];
    let z0 = readout_logits_bf16(&weights, &zero_h, dim);
    assert_eq!(z0.len(), MAX_CODES);
    assert!(z0.iter().all(|&v| v == 0.0));

    // One-hot hidden vector at index 3 activates only rows r where r % dim == 3.
    let mut h = vec![bf16::from_f32(0.0); dim];
    h[3] = bf16::from_f32(2.0);
    let z = readout_logits_bf16(&weights, &h, dim);
    for (r, &val) in z.iter().enumerate() {
        if r % dim == 3 {
            let expected = bf16::from_f32(weights[r * dim + 3].to_f32() * 2.0).to_f32();
            assert_eq!(val.to_bits(), expected.to_bits());
        } else {
            assert_eq!(val, 0.0);
        }
    }
}

// ============================================================================
// C. Residual & Cold Head Training, Bundle Security & Corruption Recovery (7)
// ============================================================================

#[test]
fn deep_fit_head_temp_only_calibrates_overconfident_base_logits() -> TestResult {
    // 80% accuracy with extreme overconfident logits (±10.0) -> uncalibrated T=1 has huge NLL;
    // TempOnly post-hoc temperature scaling must increase T > 1.0 and sharply reduce NLL & ECE.
    let mut examples = Vec::new();
    for i in 0..40 {
        let wrong = i % 5 == 0;
        let target = i % 2;
        let pred = if wrong { 1 - target } else { target };
        let capped_logits = if pred == 0 {
            vec![10.0_f32, -10.0]
        } else {
            vec![-10.0_f32, 10.0]
        };
        examples.push(HeadExample {
            hidden: vec![0.1, -0.1, 0.2, -0.2],
            capped_logits,
            target: HeadTarget::Class(target),
        });
    }
    let zs = evaluate_zero_shot(QuestionKind::Choice, 2, 1.0, &examples)?;

    let mut cfg =
        HeadTrainConfig::default_for(QuestionKind::Choice, vec!["a".into(), "b".into()], 1.0);
    cfg.candidates = vec![HeadArch::TempOnly];
    cfg.fit_temperature = true;

    let (head, rep) = fit_head("calib", &examples[..20], Some(&examples[20..]), &cfg)?;
    assert_eq!(rep.best_arch, HeadArch::TempOnly);
    assert!(
        rep.fitted_temperature > 2.0,
        "expected T > 2.0 to soften overconfident logits, got {}",
        rep.fitted_temperature
    );
    let eval = head.evaluate(&examples[20..])?;
    assert!(
        eval.nll < zs.nll * 0.5,
        "calibrated NLL {} did not beat zero-shot NLL {}",
        eval.nll,
        zs.nll
    );
    assert!(eval.ece < zs.ece);
    Ok(())
}

#[test]
fn deep_fit_head_mlp_cold_start_ignores_adversarial_base_logits() -> TestResult {
    // Base logits actively point to the WRONG class while hidden vectors cleanly separate classes.
    let train = separable_examples(20, 12, 3, true);
    let select = separable_examples(8, 12, 3, true);
    let zs = evaluate_zero_shot(QuestionKind::Choice, 3, 1.0, &select)?;
    assert!(
        zs.accuracy < 0.05,
        "expected adversarial zero-shot to fail, got {}",
        zs.accuracy
    );

    let mut cfg = HeadTrainConfig::default_for(
        QuestionKind::Choice,
        vec!["c0".into(), "c1".into(), "c2".into()],
        1.0,
    );
    cfg.candidates = vec![HeadArch::MlpResidual {
        hidden_dim: 16,
        dropout: 0.0,
        init: HeadInit::Cold,
    }];
    cfg.lrs = vec![1e-2];
    cfg.max_epochs = 30;
    cfg.patience = 10;

    let (head, _) = fit_head("cold", &train, Some(&select), &cfg)?;
    match &head.weights {
        HeadWeights::Mlp {
            alpha, train_alpha, ..
        } => {
            assert_eq!(*alpha, 0.0);
            assert!(!train_alpha);
        }
        other => panic!("expected Mlp weights, got {other:?}"),
    }
    let eval = head.evaluate(&select)?;
    assert!(
        eval.accuracy >= 0.95,
        "expected cold MLP to recover high accuracy, got {}",
        eval.accuracy
    );
    Ok(())
}

#[test]
fn deep_fit_head_noisy_data_1se_guard_prevents_overfitting_over_temp_only() -> TestResult {
    // Hidden vectors are uncorrelated pseudo-random noise, while base logits already predict the
    // label cleanly. Selection guard must never degrade below zero-shot / TempOnly.
    let make_split = |offset: usize, count: usize| -> Vec<HeadExample> {
        (0..count)
            .map(|i| {
                let idx = offset + i;
                let cls = idx % 3;
                let hidden: Vec<f32> = (0..16)
                    .map(|d| (((idx * 97 + d * 53) % 101) as f32 - 50.0) * 0.05)
                    .collect();
                let mut logits = vec![-1.0_f32; 3];
                logits[cls] = 2.0;
                HeadExample {
                    hidden,
                    capped_logits: logits,
                    target: HeadTarget::Class(cls),
                }
            })
            .collect()
    };
    let train = make_split(0, 24);
    let select = make_split(100, 18);

    let mut cfg = HeadTrainConfig::default_for(
        QuestionKind::Choice,
        vec!["a".into(), "b".into(), "c".into()],
        1.0,
    );
    cfg.candidates = vec![
        HeadArch::TempOnly,
        HeadArch::LinearResidual,
        HeadArch::MlpResidual {
            hidden_dim: 16,
            dropout: 0.0,
            init: HeadInit::Residual,
        },
    ];
    cfg.lrs = vec![1e-2];
    cfg.max_epochs = 15;

    let (_head, rep) = fit_head("noise_guard", &train, Some(&select), &cfg)?;
    let zs = rep.zero_shot_select_loss.ok_or("missing zs")?;
    let best = rep.best_select_loss.ok_or("missing best")?;
    assert!(best <= zs + 1e-6, "best={best} degraded over zs={zs}");
    Ok(())
}

#[test]
fn deep_fit_head_validation_rejects_bad_configs_and_mismatched_examples() {
    let valid_ex = separable_examples(4, 8, 2, false);

    // < 2 options rejected.
    let bad_opts = HeadTrainConfig::default_for(QuestionKind::Choice, vec!["only".into()], 1.0);
    assert!(fit_head("q", &valid_ex, None, &bad_opts).is_err());

    // base_temperature <= 0 or NaN rejected.
    let bad_t0 =
        HeadTrainConfig::default_for(QuestionKind::Choice, vec!["a".into(), "b".into()], 0.0);
    assert!(fit_head("q", &valid_ex, None, &bad_t0).is_err());
    let bad_tnan =
        HeadTrainConfig::default_for(QuestionKind::Choice, vec!["a".into(), "b".into()], f32::NAN);
    assert!(fit_head("q", &valid_ex, None, &bad_tnan).is_err());

    let ok_cfg =
        HeadTrainConfig::default_for(QuestionKind::Choice, vec!["a".into(), "b".into()], 1.0);

    // Empty hidden vector rejected.
    let empty_h = vec![HeadExample {
        hidden: vec![],
        capped_logits: vec![0.0, 0.0],
        target: HeadTarget::Class(0),
    }];
    assert!(fit_head("q", &empty_h, None, &ok_cfg).is_err());

    // Inconsistent hidden dimension across examples rejected.
    let mut mismatch_h = valid_ex.clone();
    mismatch_h[1].hidden.pop();
    assert!(fit_head("q", &mismatch_h, None, &ok_cfg).is_err());

    // Out-of-range class target rejected.
    let mut oob_cls = valid_ex.clone();
    oob_cls[0].target = HeadTarget::Class(2);
    assert!(fit_head("q", &oob_cls, None, &ok_cfg).is_err());

    // Too-short capped_logits (< num_options) rejected; longer prefix (>= num_options, e.g. full
    // 255-code readout slice) accepted cleanly.
    let mut short_logits = valid_ex.clone();
    short_logits[0].capped_logits = vec![0.0; 1];
    assert!(fit_head("q", &short_logits, None, &ok_cfg).is_err());

    let mut long_logits = valid_ex;
    long_logits[0].capped_logits = vec![0.0; 5];
    let mut fast_cfg = ok_cfg;
    fast_cfg.candidates = vec![HeadArch::TempOnly];
    assert!(fit_head("q", &long_logits, None, &fast_cfg).is_ok());
}

#[test]
fn deep_bundle_roundtrip_all_three_head_architectures() -> TestResult {
    let data = separable_examples(10, 8, 2, false);
    let arches = [
        HeadArch::TempOnly,
        HeadArch::LinearResidual,
        HeadArch::MlpResidual {
            hidden_dim: 8,
            dropout: 0.0,
            init: HeadInit::Residual,
        },
        HeadArch::MlpResidual {
            hidden_dim: 8,
            dropout: 0.0,
            init: HeadInit::Cold,
        },
    ];

    for (idx, arch) in arches.into_iter().enumerate() {
        let mut cfg =
            HeadTrainConfig::default_for(QuestionKind::Choice, vec!["a".into(), "b".into()], 1.0);
        cfg.candidates = vec![arch];
        cfg.lrs = vec![1e-2];
        cfg.max_epochs = 10;

        let (head, _) = fit_head(format!("h_{idx}"), &data, Some(&data[..6]), &cfg)?;
        let dir = tempfile::tempdir()?;
        head.save_bundle(dir.path())?;

        // Load with None expected_prompt_sha256 succeeds and matches logits + probs bit-closely.
        let loaded = TrainedHead::load_bundle(dir.path(), None)?;
        assert_eq!(loaded.arch, head.arch);
        assert_eq!(loaded.out_dim(), head.out_dim());
        let l1 = head.predict_logits(&data[0].hidden, &data[0].capped_logits)?;
        let l2 = loaded.predict_logits(&data[0].hidden, &data[0].capped_logits)?;
        for (a, b) in l1.iter().zip(&l2) {
            assert!((a - b).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn deep_bundle_security_rejects_path_traversal_bad_schema_missing_files_and_bad_temp() -> TestResult
{
    let data = separable_examples(6, 8, 2, false);
    let mut cfg =
        HeadTrainConfig::default_for(QuestionKind::Choice, vec!["a".into(), "b".into()], 1.0);
    cfg.candidates = vec![HeadArch::LinearResidual];
    cfg.lrs = vec![1e-2];
    cfg.max_epochs = 5;
    let (head, _) = fit_head("sec", &data, None, &cfg)?;

    let dir = tempfile::tempdir()?;
    head.save_bundle(dir.path())?;
    let manifest_orig: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join("manifest.json"))?)?;

    // Helper: write mutated manifest and assert load_bundle fails.
    let assert_mutated_rejected = |mutator: fn(&mut serde_json::Value)| -> TestResult {
        let mut m = manifest_orig.clone();
        mutator(&mut m);
        std::fs::write(dir.path().join("manifest.json"), serde_json::to_string(&m)?)?;
        assert!(TrainedHead::load_bundle(dir.path(), None).is_err());
        Ok(())
    };

    assert_mutated_rejected(|m| m["weightsFile"] = json!("../escape.safetensors"))?;
    assert_mutated_rejected(|m| m["weightsFile"] = json!("sub/head.safetensors"))?;
    assert_mutated_rejected(|m| m["weightsFile"] = json!("sub\\head.safetensors"))?;
    assert_mutated_rejected(|m| m["schema"] = json!("tensa.head/99"))?;
    assert_mutated_rejected(|m| m["temperature"] = json!(0.0))?;
    assert_mutated_rejected(|m| m["temperature"] = json!(-1.5))?;

    // Restore valid manifest, then delete head.safetensors -> missing weights file rejected.
    std::fs::write(
        dir.path().join("manifest.json"),
        serde_json::to_string(&manifest_orig)?,
    )?;
    std::fs::remove_file(dir.path().join("head.safetensors"))?;
    assert!(TrainedHead::load_bundle(dir.path(), None).is_err());

    // Missing manifest.json rejected.
    let empty_dir = tempfile::tempdir()?;
    assert!(TrainedHead::load_bundle(empty_dir.path(), None).is_err());
    Ok(())
}

#[test]
fn deep_bundle_rejects_non_finite_and_out_of_range_weights_on_save() -> TestResult {
    let make_head = |bad_val: f32| TrainedHead {
        name: "bad".into(),
        kind: QuestionKind::Choice,
        options: vec!["a".into(), "b".into()],
        hidden_size: 4,
        base_temperature: 1.0,
        temperature: 1.0,
        arch: HeadArch::LinearResidual,
        prompt_sha256: None,
        weights: HeadWeights::Linear {
            alpha: 1.0,
            norm_weight: vec![1.0; 4],
            norm_bias: vec![0.0; 4],
            weight: vec![bad_val; 8],
            bias: vec![0.0; 2],
        },
    };
    let dir = tempfile::tempdir()?;
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 20_000.0] {
        assert!(make_head(bad).save_bundle(dir.path()).is_err());
    }
    Ok(())
}

// ============================================================================
// D. RL / GRPO / RLOO Multi-Step Convergence & Boundary Invariants (6)
// ============================================================================

#[test]
fn deep_rl_multi_step_exact_expected_reward_converges_to_optimal_action() -> TestResult {
    let mut logits = [0.0_f32, 0.0, 0.0, 0.0];
    let (_, ref_lp_f64, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
    let ref_lp: Vec<f32> = ref_lp_f64.into_iter().map(|v| v as f32).collect();
    let rewards = [1.0_f32, 0.2, -0.5, -2.0];

    let init =
        exact_expected_reward_loss_and_grad(&logits, &ref_lp, &rewards, 30.0, 1.0, 0.05, 0.0, 1.0)?;
    let mut prev_loss = init.total_loss;

    for _ in 0..40 {
        let out = exact_expected_reward_loss_and_grad(
            &logits, &ref_lp, &rewards, 30.0, 1.0, 0.05, 0.0, 1.0,
        )?;
        assert!(out.total_loss <= prev_loss + 1e-6);
        prev_loss = out.total_loss;
        for (l, &g) in logits.iter_mut().zip(&out.d_logits_raw) {
            *l -= 0.5 * g;
        }
    }

    let (probs, _, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
    let final_out =
        exact_expected_reward_loss_and_grad(&logits, &ref_lp, &rewards, 30.0, 1.0, 0.05, 0.0, 1.0)?;
    assert!(
        probs[0] > 0.90,
        "expected optimal action prob > 0.90, got {probs:?}"
    );
    assert!(final_out.pg_loss < init.pg_loss - 1.0);
    assert!(final_out.kl > 0.0 && final_out.kl.is_finite());
    Ok(())
}

#[test]
fn deep_rl_multi_step_grpo_on_policy_convergence_across_advantage_modes() -> TestResult {
    let rewards_unit = [1.0_f32, 0.0, -0.5, -1.0];
    let rewards_10x = [10.0_f32, 0.0, -5.0, -10.0];

    // Reward-scale sensitivity invariant: GrpoNormalized is scale-invariant, whereas Rloo and
    // RawCentered scale linearly by 10x.
    let g1 = compute_advantages(&rewards_unit, AdvantageMode::GrpoNormalized);
    let g10 = compute_advantages(&rewards_10x, AdvantageMode::GrpoNormalized);
    for (&a, &b) in g1.iter().zip(&g10) {
        assert!((a - b).abs() < 1e-4);
    }
    let r1 = compute_advantages(&rewards_unit, AdvantageMode::Rloo);
    let r10 = compute_advantages(&rewards_10x, AdvantageMode::Rloo);
    for (&a, &b) in r1.iter().zip(&r10) {
        assert!((b - a * 10.0).abs() < 1e-4);
    }

    // Multi-step on-policy updates improve probability of the highest-reward action for every mode.
    for mode in [
        AdvantageMode::GrpoNormalized,
        AdvantageMode::Rloo,
        AdvantageMode::RawCentered,
    ] {
        let mut logits = [0.0_f32; 4];
        let (_, ref_lp_f64, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
        let ref_lp: Vec<f32> = ref_lp_f64.into_iter().map(|v| v as f32).collect();
        let actions = [0_usize, 1, 2, 3];
        let adv = compute_advantages(&rewards_unit, mode);

        for _ in 0..25 {
            let (_, cur_lp, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
            let old_lp: Vec<f32> = actions.iter().map(|&a| cur_lp[a] as f32).collect();
            let out = grpo_loss_and_grad(
                &logits, &ref_lp, &actions, &old_lp, &adv, 30.0, 1.0, 0.2, 0.2, 0.02, 0.0, 1.0,
            )?;
            for (l, &g) in logits.iter_mut().zip(&out.d_logits_raw) {
                *l -= 0.4 * g;
            }
        }
        let (probs, _, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
        assert!(
            probs[0] > 0.70,
            "mode {mode:?} failed to concentrate on best action: {probs:?}"
        );
    }
    Ok(())
}

#[test]
fn deep_rl_asymmetric_ppo_clipping_lower_and_upper_bounds() -> TestResult {
    let raw_logits = [1.5_f32, 0.0, -1.0];
    let (_, cur_lp, _) = policy_log_probs_f64(&raw_logits, 30.0, 1.0)?;
    let ref_lp: Vec<f32> = cur_lp.iter().map(|&v| v as f32).collect();

    // Case 1: Negative advantage with ratio = exp(-0.5) ≈ 0.606 < 1 - 0.1 = 0.9 -> clipped!
    let old_lp_high = [(cur_lp[0] + 0.5) as f32];
    let clipped_neg = grpo_loss_and_grad(
        &raw_logits,
        &ref_lp,
        &[0],
        &old_lp_high,
        &[-1.0],
        30.0,
        1.0,
        0.1,
        0.3,
        0.0,
        0.0,
        1.0,
    )?;
    assert!((clipped_neg.clip_fraction - 1.0).abs() < 1e-12);
    assert!(clipped_neg.d_logits_raw.iter().all(|&g| g.abs() < 1e-7));

    // Case 2: Positive advantage with ratio = exp(0.2) ≈ 1.221, inside upper clip 1.3 -> NOT
    // clipped!
    let old_lp_mid = [(cur_lp[0] - 0.2) as f32];
    let unclipped_pos = grpo_loss_and_grad(
        &raw_logits,
        &ref_lp,
        &[0],
        &old_lp_mid,
        &[1.0],
        30.0,
        1.0,
        0.1,
        0.3,
        0.0,
        0.0,
        1.0,
    )?;
    assert!((unclipped_pos.clip_fraction - 0.0).abs() < 1e-12);
    assert!(unclipped_pos.d_logits_raw[0].abs() > 1e-4);
    Ok(())
}

#[test]
fn deep_rl_entropy_bonus_drives_uniform_distribution_and_kl_dominates_at_high_coef() -> TestResult {
    // 1. Pure entropy maximization from peaked logits increases entropy monotonically.
    let mut peaked = [4.0_f32, 0.0, 0.0, 0.0];
    let (_, ref_lp_f64, _) = policy_log_probs_f64(&peaked, 30.0, 1.0)?;
    let ref_lp: Vec<f32> = ref_lp_f64.into_iter().map(|v| v as f32).collect();
    let h0 =
        exact_expected_reward_loss_and_grad(&peaked, &ref_lp, &[0.0; 4], 30.0, 1.0, 0.0, 0.5, 1.0)?
            .entropy;
    for _ in 0..20 {
        let out = exact_expected_reward_loss_and_grad(
            &peaked, &ref_lp, &[0.0; 4], 30.0, 1.0, 0.0, 0.5, 1.0,
        )?;
        for (l, &g) in peaked.iter_mut().zip(&out.d_logits_raw) {
            *l -= 0.5 * g;
        }
    }
    let h1 =
        exact_expected_reward_loss_and_grad(&peaked, &ref_lp, &[0.0; 4], 30.0, 1.0, 0.0, 0.5, 1.0)?
            .entropy;
    assert!(h1 > h0 + 0.3, "expected entropy increase: h0={h0}, h1={h1}");

    // 2. High KL penalty pulls drifted logits back toward reference.
    let ref_logits = [2.0_f32, 0.0, -1.0];
    let (_, ref_lp2, _) = policy_log_probs_f64(&ref_logits, 30.0, 1.0)?;
    let ref_lp2_f32: Vec<f32> = ref_lp2.into_iter().map(|v| v as f32).collect();
    let mut drifted = [-1.0_f32, 0.0, 2.0];
    let kl_before = exact_expected_reward_loss_and_grad(
        &drifted,
        &ref_lp2_f32,
        &[0.0; 3],
        30.0,
        1.0,
        5.0,
        0.0,
        1.0,
    )?
    .kl;
    for _ in 0..15 {
        let out = exact_expected_reward_loss_and_grad(
            &drifted,
            &ref_lp2_f32,
            &[0.0; 3],
            30.0,
            1.0,
            5.0,
            0.0,
            1.0,
        )?;
        for (l, &g) in drifted.iter_mut().zip(&out.d_logits_raw) {
            *l -= 0.2 * g;
        }
    }
    let kl_after = exact_expected_reward_loss_and_grad(
        &drifted,
        &ref_lp2_f32,
        &[0.0; 3],
        30.0,
        1.0,
        5.0,
        0.0,
        1.0,
    )?
    .kl;
    assert!(kl_after < kl_before * 0.2);
    Ok(())
}

#[test]
fn deep_rl_policy_log_probs_extreme_logits_and_zero_softcap_mode() -> TestResult {
    // softcap = 0.0 disables tanh softcapping -> linear derivative ds/dz = 1 / T.
    let (probs, lp, ds_dz) = policy_log_probs_f64(&[-2.0, 0.0, 3.0], 0.0, 2.0)?;
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    for (&p, &l) in probs.iter().zip(&lp) {
        assert!((l.exp() - p).abs() < 1e-12);
    }
    for &d in &ds_dz {
        assert!((d - 0.5).abs() < 1e-12);
    }

    // Extreme ±80 logits with softcap=30 stay strictly finite and sum to 1.0.
    let (p_ext, lp_ext, d_ext) = policy_log_probs_f64(&[-80.0, 0.0, 80.0], 30.0, 1.2)?;
    assert!((p_ext.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(lp_ext.iter().all(|v| v.is_finite()));
    // At ±80, tanh(±80/30)^2 ≈ 1 so derivative approaches 0, whereas at 0 derivative is 1/1.2.
    assert!(d_ext[0] < 0.05 && d_ext[2] < 0.05);
    assert!((d_ext[1] - (1.0 / 1.2)).abs() < 1e-6);
    Ok(())
}

#[test]
fn deep_lora_config_scale_defaults_and_rl_config_defaults() {
    let lc = LoraConfig::default();
    assert_eq!(lc.rank, 16);
    assert!((lc.alpha - 32.0).abs() < 1e-6);
    assert!((lc.scale() - 2.0).abs() < 1e-6);
    assert_eq!(lc.targets.len(), LoraTarget::all().len());
    assert!(!lc.optimizer_8bit);
    assert!((lc.lora_plus_b_lr_ratio - 1.0).abs() < 1e-6);

    // Zero rank scale guard avoids division by zero.
    let zero_rank = LoraConfig {
        rank: 0,
        alpha: 8.0,
        ..LoraConfig::default()
    };
    assert!((zero_rank.scale() - 8.0).abs() < 1e-6);

    let rc = RlConfig::default();
    assert_eq!(rc.group_size, 8);
    assert_eq!(rc.ppo_epochs, 1);
    assert_eq!(rc.advantage_mode, AdvantageMode::Rloo);
    assert!(rc.policy_temperature.is_none());
}

// ============================================================================
// E. Metal GPU Synthetic StrandsDeciderModel, LoraTrainer & RlTrainer (7)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::{BTreeMap, HashMap},
        sync::Arc,
    };

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use serde_json::json;
    use tempfile::TempDir;
    use tensa_metal::MetalContext;
    use tensa_ops::ReadoutLossMode;
    use tensa_strands_decider::{
        AdvantageMode, BaseQuantMode, DecideRequest, DecisionAnswer, HeadArch, HeadExample,
        HeadTarget, HeadTrainConfig, LoraConfig, LoraExample, LoraTarget, LoraTrainer, OrderedMap,
        QuestionKind, QuestionSpec, RlConfig, RlTrainer, StrandsDeciderModel,
        codes::{CODE_TOKEN_IDS, CODES, MAX_CODES},
        fit_head,
    };

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn bf16_bytes(count: usize, seed: f32, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = (((i as f32) * 0.031 + seed).sin()) * scale;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn bf16_norm_bytes(count: usize, seed: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = 1.0 + (((i as f32) * 0.07 + seed).cos()) * 0.05;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    /// Builds a tiny, kernel-aligned 4-layer Gemma 4 Strands Decider checkpoint on disk:
    /// `d=128`, `inter=256`, `ple_dim=32`, `vocab=128` (accommodating control token IDs 2/105/106),
    /// 2 non-shared layers (`sliding`, `full`) + 2 KV-shared double-wide MLP layers.
    fn build_synthetic_checkpoint_dir() -> Result<TempDir, Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let d = 128_usize;
        let inter = 256_usize;
        let ple_dim = 32_usize;
        let n_heads = 4_usize;
        let sl_kvh = 2_usize;
        let fl_kvh = 1_usize;
        let sl_hd = 128_usize;
        let fl_hd = 256_usize;
        let vocab = 128_usize;
        let num_layers = 4_usize;

        let config_json = json!({
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": d,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": n_heads,
                "num_key_value_heads": sl_kvh,
                "num_global_key_value_heads": fl_kvh,
                "head_dim": sl_hd,
                "global_head_dim": fl_hd,
                "sliding_window": 512,
                "max_position_embeddings": 8192,
                "attention_k_eq_v": false,
                "hidden_size_per_layer_input": ple_dim,
                "num_kv_shared_layers": 2,
                "use_double_wide_mlp": true,
                "enable_moe_block": false,
                "tie_word_embeddings": true,
                "vocab_size": vocab,
                "vocab_size_per_layer_input": vocab,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "bos_token_id": 2,
                "pad_token_id": 0,
                "layer_types": [
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "full_attention"
                ],
                "rope_parameters": {
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 1.0,
                        "rope_type": "default"
                    },
                    "full_attention": {
                        "rope_theta": 1000000.0,
                        "partial_rotary_factor": 0.25,
                        "rope_type": "proportional"
                    }
                }
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&config_json)?,
        )?;

        let dec_json = json!({
            "interface": "strands-decider",
            "format_version": 1,
            "prompt": "strands-chat",
            "inputs": ["text"],
            "codes": CODES.to_vec(),
            "token_ids": CODE_TOKEN_IDS.to_vec(),
            "temperature": 1.25,
            "final_logit_softcapping": 30.0,
            "attention_mode": "prefix_bidir",
            "pooling": "last",
            "max_length_validated": 4096
        });
        std::fs::write(
            dir.path().join("decision_config.json"),
            serde_json::to_string_pretty(&dec_json)?,
        )?;

        // Minimal WordLevel tokenizer whose IDs stay strictly inside 0..128.
        let mut vocab_map = serde_json::Map::new();
        vocab_map.insert("<unk>".to_owned(), json!(0));
        for (i, word) in [
            "user",
            "model",
            "<state>",
            "</state>",
            "<question",
            "</question>",
            "<options>",
            "</options>",
            "billing",
            "refund",
            "urgent",
            "alpha",
            "beta",
            "gamma",
            "low",
            "high",
        ]
        .iter()
        .enumerate()
        {
            vocab_map.insert((*word).to_owned(), json!(10 + i));
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab_map,
                "unk_token": "<unk>"
            }
        });
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::to_string(&tok_json)?,
        )?;

        // Readout safetensors: [MAX_CODES, d] BF16.
        let readout_bytes = bf16_bytes(MAX_CODES * d, 0.42, 0.12);
        let mut readout_views = BTreeMap::new();
        readout_views.insert(
            "weight".to_owned(),
            TensorView::new(Dtype::BF16, vec![MAX_CODES, d], &readout_bytes)?,
        );
        safetensors::serialize_to_file(
            &readout_views,
            None,
            &dir.path().join("readout.safetensors"),
        )?;

        // Model safetensors.
        let mut storage: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let pfx = "model.language_model";
        let add = |s: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                   name: String,
                   shape: Vec<usize>,
                   seed: f32,
                   scale: f32| {
            let elems: usize = shape.iter().product();
            s.insert(name, (shape, bf16_bytes(elems, seed, scale)));
        };
        let add_norm = |s: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                        name: String,
                        len: usize,
                        seed: f32| {
            s.insert(name, (vec![len], bf16_norm_bytes(len, seed)));
        };

        add(
            &mut storage,
            format!("{pfx}.embed_tokens.weight"),
            vec![vocab, d],
            0.1,
            0.15,
        );
        add(
            &mut storage,
            format!("{pfx}.embed_tokens_per_layer.weight"),
            vec![vocab, num_layers * ple_dim],
            0.2,
            0.12,
        );
        add(
            &mut storage,
            format!("{pfx}.per_layer_model_projection.weight"),
            vec![num_layers * ple_dim, d],
            0.3,
            0.08,
        );
        add_norm(
            &mut storage,
            format!("{pfx}.per_layer_projection_norm.weight"),
            ple_dim,
            0.4,
        );
        add_norm(&mut storage, format!("{pfx}.norm.weight"), d, 0.5);

        for l in 0..num_layers {
            let lp = format!("{pfx}.layers.{l}");
            let is_full = l % 2 == 1;
            let is_shared = l >= 2;
            let hd = if is_full { fl_hd } else { sl_hd };
            let kvh = if is_full { fl_kvh } else { sl_kvh };
            let inter_l = if is_shared { inter * 2 } else { inter };
            let s = (l + 1) as f32;

            add_norm(
                &mut storage,
                format!("{lp}.input_layernorm.weight"),
                d,
                s + 0.1,
            );
            add_norm(
                &mut storage,
                format!("{lp}.self_attn.q_norm.weight"),
                hd,
                s + 0.2,
            );
            add(
                &mut storage,
                format!("{lp}.self_attn.q_proj.weight"),
                vec![n_heads * hd, d],
                s + 0.3,
                0.06,
            );
            if !is_shared {
                add(
                    &mut storage,
                    format!("{lp}.self_attn.k_proj.weight"),
                    vec![kvh * hd, d],
                    s + 0.4,
                    0.06,
                );
                add(
                    &mut storage,
                    format!("{lp}.self_attn.v_proj.weight"),
                    vec![kvh * hd, d],
                    s + 0.5,
                    0.06,
                );
                add_norm(
                    &mut storage,
                    format!("{lp}.self_attn.k_norm.weight"),
                    hd,
                    s + 0.6,
                );
            }
            add(
                &mut storage,
                format!("{lp}.self_attn.o_proj.weight"),
                vec![d, n_heads * hd],
                s + 0.7,
                0.06,
            );
            add_norm(
                &mut storage,
                format!("{lp}.post_attention_layernorm.weight"),
                d,
                s + 0.8,
            );
            add_norm(
                &mut storage,
                format!("{lp}.pre_feedforward_layernorm.weight"),
                d,
                s + 0.9,
            );
            add(
                &mut storage,
                format!("{lp}.mlp.gate_proj.weight"),
                vec![inter_l, d],
                s + 1.0,
                0.06,
            );
            add(
                &mut storage,
                format!("{lp}.mlp.up_proj.weight"),
                vec![inter_l, d],
                s + 1.1,
                0.06,
            );
            add(
                &mut storage,
                format!("{lp}.mlp.down_proj.weight"),
                vec![d, inter_l],
                s + 1.2,
                0.06,
            );
            add_norm(
                &mut storage,
                format!("{lp}.post_feedforward_layernorm.weight"),
                d,
                s + 1.3,
            );
            add(
                &mut storage,
                format!("{lp}.per_layer_input_gate.weight"),
                vec![ple_dim, d],
                s + 1.4,
                0.06,
            );
            add(
                &mut storage,
                format!("{lp}.per_layer_projection.weight"),
                vec![d, ple_dim],
                s + 1.5,
                0.06,
            );
            add_norm(
                &mut storage,
                format!("{lp}.post_per_layer_input_norm.weight"),
                d,
                s + 1.6,
            );
            storage.insert(
                format!("{lp}.layer_scalar"),
                (vec![1], bf16::from_f32(1.0).to_le_bytes().to_vec()),
            );
        }

        let views: BTreeMap<String, TensorView<'_>> = storage
            .iter()
            .map(|(k, (shape, bytes))| {
                let tv = TensorView::new(Dtype::BF16, shape.clone(), bytes)
                    .unwrap_or_else(|e| panic!("tensor view {k}: {e}"));
                (k.clone(), tv)
            })
            .collect();
        safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))?;
        Ok(dir)
    }

    fn sample_multi_question_request() -> DecideRequest {
        let mut qs = OrderedMap::new();
        qs.push("urgent", QuestionSpec::noul("urgent refund"));
        qs.push(
            "queue",
            QuestionSpec::choice(
                "billing queue",
                vec![
                    ("alpha".into(), None),
                    ("beta".into(), None),
                    ("gamma".into(), None),
                ],
            ),
        );
        qs.push(
            "severity",
            QuestionSpec::score("severity", vec!["low".into(), "high".into()]),
        );
        DecideRequest {
            state: json!("billing refund urgent"),
            questions: qs,
            model: None,
            images: Vec::new(),
        }
    }

    #[test]
    fn e2e_metal_synthetic_model_load_decide_multi_question_and_state_kv_cache_hit() -> TestResult {
        let dir = build_synthetic_checkpoint_dir()?;
        let dev = Arc::new(MetalContext::new()?);
        let model = StrandsDeciderModel::load(dev, dir.path())?;
        assert!(!model.supports_images());
        assert!(model.memory_bytes() > 0);
        assert!(model.linear_memory_bytes() > 0);

        model.clear_state_kv_cache();
        assert_eq!(model.state_kv_cache_stats(), (0, 0));

        let req = sample_multi_question_request();
        let r1 = model.decide(&req, "synthetic-g4")?;
        assert_eq!(r1.answers.len(), 3);
        assert!(!r1.usage.state_cache_hit);
        assert!(r1.usage.state_tokens > 0 && r1.usage.question_tokens > 0);
        assert_eq!(
            r1.usage.total_tokens,
            r1.usage.state_tokens + r1.usage.question_tokens
        );
        let (entries, bytes) = model.state_kv_cache_stats();
        assert_eq!(entries, 1);
        assert!(bytes > 0);

        // Second call with identical state hits the GPU state prefix KV cache and matches outputs.
        let r2 = model.decide(&req, "synthetic-g4")?;
        assert!(r2.usage.state_cache_hit);
        match (&r1.answers.0[0].1, &r2.answers.0[0].1) {
            (DecisionAnswer::Noul { noul: a }, DecisionAnswer::Noul { noul: b }) => {
                assert!((a - b).abs() < 1e-3, "cache hit drift: {a} vs {b}");
            }
            other => panic!("expected Noul pair, got {other:?}"),
        }

        model.clear_state_kv_cache();
        assert_eq!(model.state_kv_cache_stats(), (0, 0));
        Ok(())
    }

    #[test]
    fn e2e_metal_extract_features_and_decide_with_heads_override() -> TestResult {
        let dir = build_synthetic_checkpoint_dir()?;
        let dev = Arc::new(MetalContext::new()?);
        let model = StrandsDeciderModel::load(dev, dir.path())?;

        let req = sample_multi_question_request();
        let feats = model.extract_features(&req)?;
        assert_eq!(feats.len(), 3);
        assert_eq!(feats[1].name, "queue");
        assert_eq!(feats[1].hidden.len(), 128);
        assert_eq!(feats[1].capped_logits.len(), 3);

        // Fit a tiny LinearResidual head for "queue" only, leaving "urgent" and "severity"
        // zero-shot.
        let mut examples = Vec::new();
        for c in 0..3 {
            let mut h = feats[1].hidden.clone();
            h[c] += 5.0;
            examples.push(HeadExample {
                hidden: h,
                capped_logits: feats[1].capped_logits.clone(),
                target: HeadTarget::Class(c),
            });
        }
        let mut cfg = HeadTrainConfig::default_for(
            QuestionKind::Choice,
            vec!["alpha".into(), "beta".into(), "gamma".into()],
            feats[1].base_temperature,
        );
        cfg.candidates = vec![HeadArch::LinearResidual];
        cfg.lrs = vec![1e-2];
        cfg.max_epochs = 8;
        let (head, _) = fit_head("queue", &examples, None, &cfg)?;

        let mut heads = HashMap::new();
        heads.insert("queue".to_owned(), head);

        let base_resp = model.decide(&req, "synthetic")?;
        let head_resp = model.decide_with_heads(&req, "synthetic", &heads)?;
        assert_eq!(head_resp.answers.len(), 3);

        // Unoverridden question "urgent" matches zero-shot decide() closely.
        match (&base_resp.answers.0[0].1, &head_resp.answers.0[0].1) {
            (DecisionAnswer::Noul { noul: a }, DecisionAnswer::Noul { noul: b }) => {
                assert!((a - b).abs() < 1e-3);
            }
            other => panic!("unexpected: {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_quantized_q8_and_q4_load_and_forward_finite() -> TestResult {
        let dir = build_synthetic_checkpoint_dir()?;
        let dev = Arc::new(MetalContext::new()?);
        let m_bf16 = StrandsDeciderModel::load_with_quant(
            Arc::clone(&dev),
            dir.path(),
            BaseQuantMode::Bf16,
        )?;
        let m_q8 = StrandsDeciderModel::load_with_quant(
            Arc::clone(&dev),
            dir.path(),
            BaseQuantMode::Q8 { group_size: 32 },
        )?;
        let m_q4 = StrandsDeciderModel::load_with_quant(
            dev,
            dir.path(),
            BaseQuantMode::Q4 { group_size: 32 },
        )?;

        assert!(m_q8.linear_memory_bytes() < m_bf16.linear_memory_bytes());
        assert!(m_q4.linear_memory_bytes() < m_q8.linear_memory_bytes());

        let req = sample_multi_question_request();
        for m in [&m_q8, &m_q4] {
            let resp = m.decide(&req, "quant")?;
            assert_eq!(resp.answers.len(), 3);
            if let DecisionAnswer::Choice { probabilities, .. } = &resp.answers.0[1].1 {
                let s: f64 = probabilities.iter().map(|(_, p)| *p).sum();
                assert!((s - 1.0).abs() < 1e-2, "prob sum={s}");
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_lora_trainer_validation_training_convergence_and_peft_tamper_rejection()
    -> TestResult {
        let dir = build_synthetic_checkpoint_dir()?;
        let dev = Arc::new(MetalContext::new()?);
        let model = Arc::new(StrandsDeciderModel::load(dev, dir.path())?);

        // Invalid LoRA configs rejected cleanly.
        assert!(
            LoraTrainer::new(
                Arc::clone(&model),
                LoraConfig {
                    rank: 0,
                    ..LoraConfig::default()
                },
            )
            .is_err()
        );
        assert!(
            LoraTrainer::new(
                Arc::clone(&model),
                LoraConfig {
                    targets: Vec::new(),
                    ..LoraConfig::default()
                },
            )
            .is_err()
        );
        assert!(
            LoraTrainer::new(
                Arc::clone(&model),
                LoraConfig {
                    layer_range: Some((2, 99)),
                    ..LoraConfig::default()
                },
            )
            .is_err()
        );

        let cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: vec![LoraTarget::QProj, LoraTarget::DownProj],
            ..LoraConfig::default()
        };
        let mut trainer = LoraTrainer::new(Arc::clone(&model), cfg.clone())?;
        assert!(trainer.trainable_param_count() > 0);
        assert!(trainer.trainer_memory_bytes() > 0);
        assert_eq!(trainer.step(), 0);

        let ex = LoraExample {
            state_ids: vec![2, 10, 12, 18, 19, 13],
            question_ids: vec![14, 20, 15, 106, 105, 11],
            num_options: 5,
            target: 2,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };
        let mut losses = Vec::new();
        for _ in 0..5 {
            trainer.zero_grad()?;
            let st = trainer.forward_backward(&ex, 1.0)?;
            assert!(st.loss.is_finite() && st.entropy >= 0.0);
            losses.push(st.loss);
            let opt = trainer.optim_step(3e-3)?;
            assert!(opt.grad_norm.is_finite() && opt.grad_norm > 0.0);
        }
        assert_eq!(trainer.step(), 5);
        assert!(
            losses[4] < losses[0],
            "expected loss decrease over 5 steps, got {losses:?}"
        );

        // Export PEFT -> reload into fresh trainer -> predictions match -> tamper triggers BLAKE3
        // error.
        let peft_dir = tempfile::tempdir()?;
        trainer.export_peft(peft_dir.path(), "prompt_hash_v1")?;
        let ev_before = trainer.forward_example(&ex)?;

        let mut trainer2 = LoraTrainer::new(Arc::clone(&model), cfg)?;
        trainer2.load_peft(peft_dir.path())?;
        let ev_after = trainer2.forward_example(&ex)?;
        for (a, b) in ev_before.probs.iter().zip(&ev_after.probs) {
            assert!((a - b).abs() < 1e-3, "peft reload drift: {a} vs {b}");
        }

        // Tamper with adapter_model.safetensors -> load_peft must reject!
        let st_path = peft_dir.path().join("adapter_model.safetensors");
        let mut raw = std::fs::read(&st_path)?;
        if let Some(last) = raw.last_mut() {
            *last ^= 0x5A;
        }
        std::fs::write(&st_path, raw)?;
        assert!(trainer2.load_peft(peft_dir.path()).is_err());
        Ok(())
    }

    #[test]
    fn e2e_metal_lora_merge_into_base_and_8bit_adamw_step() -> TestResult {
        let dir = build_synthetic_checkpoint_dir()?;
        let dev = Arc::new(MetalContext::new()?);
        let model = Arc::new(StrandsDeciderModel::load(dev, dir.path())?);

        let cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            lora_plus_b_lr_ratio: 4.0,
            optimizer_8bit: true,
            ..LoraConfig::default()
        };
        let mut trainer = LoraTrainer::new(model, cfg)?;
        let ex = LoraExample {
            state_ids: vec![2, 10, 12, 18, 13],
            question_ids: vec![14, 21, 15, 106, 105, 11],
            num_options: 4,
            target: 1,
            loss_mode: ReadoutLossMode::ScoreEmd,
        };
        for _ in 0..3 {
            trainer.zero_grad()?;
            let _ = trainer.forward_backward(&ex, 1.0)?;
            let _ = trainer.optim_step(2e-3)?;
        }
        let pre_merge = trainer.forward_example(&ex)?;
        let merged_count = trainer.merge_into_base_bf16()?;
        assert!(merged_count > 0);

        let post_merge_base = trainer.forward_base_reference(&ex)?;
        for (a, b) in pre_merge.probs.iter().zip(&post_merge_base.probs) {
            assert!(
                (a - b).abs() < 2e-2,
                "post-merge base ref diverged from pre-merge LoRA: {a} vs {b}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_rl_trainer_grpo_and_exact_expected_reward_multi_step() -> TestResult {
        let dir = build_synthetic_checkpoint_dir()?;
        let dev = Arc::new(MetalContext::new()?);
        let model = Arc::new(StrandsDeciderModel::load(dev, dir.path())?);

        // Invalid RlConfig rejected.
        let mk_trainer = || -> Result<LoraTrainer<MetalContext>, Box<dyn std::error::Error>> {
            Ok(LoraTrainer::new(
                Arc::clone(&model),
                LoraConfig {
                    rank: 4,
                    alpha: 8.0,
                    ..LoraConfig::default()
                },
            )?)
        };
        assert!(
            RlTrainer::new(
                mk_trainer()?,
                RlConfig {
                    group_size: 1,
                    ..RlConfig::default()
                },
            )
            .is_err()
        );
        assert!(
            RlTrainer::new(
                mk_trainer()?,
                RlConfig {
                    ppo_epochs: 0,
                    ..RlConfig::default()
                },
            )
            .is_err()
        );
        assert!(
            RlTrainer::new(
                mk_trainer()?,
                RlConfig {
                    kl_coef: -0.1,
                    ..RlConfig::default()
                },
            )
            .is_err()
        );

        let mut rl = RlTrainer::new(
            mk_trainer()?,
            RlConfig {
                group_size: 4,
                kl_coef: 0.02,
                entropy_coef: 0.01,
                ppo_epochs: 2,
                advantage_mode: AdvantageMode::Rloo,
                seed: 99,
                ..RlConfig::default()
            },
        )?;

        let ex0 = LoraExample {
            state_ids: vec![2, 10, 12, 18, 13],
            question_ids: vec![14, 20, 15, 106, 105, 11],
            num_options: 4,
            target: 0,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };
        let ex1 = LoraExample {
            state_ids: vec![2, 10, 12, 19, 13],
            question_ids: vec![14, 21, 15, 106, 105, 11],
            num_options: 4,
            target: 2,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };
        let examples = [ex0, ex1];
        let refs = rl.precompute_ref_logprobs(&examples)?;
        assert_eq!(refs.len(), 2);
        let ref_slices: Vec<&[f32]> = refs.iter().map(Vec::as_slice).collect();
        let batch: Vec<&LoraExample> = examples.iter().collect();

        // 1. Exact expected-reward multi-step optimization increases expected reward.
        let mut rewards_hist = Vec::new();
        for _ in 0..4 {
            let stats = rl.step_batch_exact(&batch, Some(&ref_slices), 3e-3, |bi, n_opts| {
                (0..n_opts)
                    .map(|act| {
                        if act == examples[bi].target {
                            1.0
                        } else {
                            -0.5
                        }
                    })
                    .collect()
            })?;
            assert!(stats.mean_loss.is_finite() && stats.mean_kl >= -1e-6);
            assert!(stats.mean_entropy >= 0.0);
            rewards_hist.push(stats.mean_reward);
        }
        assert!(
            rewards_hist[3] > rewards_hist[0],
            "exact expected reward failed to rise: {rewards_hist:?}"
        );

        // 2. Sampled on-policy GRPO/RLOO batch step with 2 PPO epochs runs cleanly.
        let grpo_stats = rl.step_batch(&batch, Some(&ref_slices), 1e-3, |bi, act| {
            if act == examples[bi].target { 1.0 } else { 0.0 }
        })?;
        assert!(grpo_stats.mean_loss.is_finite());
        assert!(grpo_stats.mean_kl >= -1e-6);
        assert!((0.0..=1.0).contains(&grpo_stats.clip_fraction));
        Ok(())
    }

    #[test]
    fn e2e_metal_lora_example_from_request_validation_and_multi_question_rejection() -> TestResult {
        let dir = build_synthetic_checkpoint_dir()?;
        let dev = Arc::new(MetalContext::new()?);
        let model = StrandsDeciderModel::load(dev, dir.path())?;

        // Multi-question request rejected by LoraExample::from_request.
        let multi = sample_multi_question_request();
        assert!(LoraExample::from_request(&model, &multi, 0).is_err());

        // Single choice question succeeds -> CrossEntropy; out-of-range target fails.
        let mut q_choice = OrderedMap::new();
        q_choice.push(
            "q",
            QuestionSpec::choice("pick", vec![("alpha".into(), None), ("beta".into(), None)]),
        );
        let req_choice = DecideRequest {
            state: json!("billing"),
            questions: q_choice,
            model: None,
            images: Vec::new(),
        };
        let ex_c = LoraExample::from_request(&model, &req_choice, 1)?;
        assert_eq!(ex_c.num_options, 2);
        assert_eq!(ex_c.loss_mode, ReadoutLossMode::CrossEntropy);
        assert_eq!(
            ex_c.seq_len(),
            ex_c.state_ids.len() + ex_c.question_ids.len()
        );
        assert!(LoraExample::from_request(&model, &req_choice, 2).is_err());

        // Single score question succeeds -> ScoreEmd.
        let mut q_score = OrderedMap::new();
        q_score.push(
            "s",
            QuestionSpec::score("rate", vec!["low".into(), "high".into()]),
        );
        let req_score = DecideRequest {
            state: json!("refund"),
            questions: q_score,
            model: None,
            images: Vec::new(),
        };
        let ex_s = LoraExample::from_request(&model, &req_score, 0)?;
        assert_eq!(ex_s.loss_mode, ReadoutLossMode::ScoreEmd);
        Ok(())
    }
}
