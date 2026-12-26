//! Strictly orthogonal end-to-end integration tests for `index-tts-rs-director`
//! (Domain D31 of `clade:VP-50`).
//!
//! Covers inline control range parsing, multi-speaker/voice & language switching,
//! 8-class emotion combinations/aliases/reset, speed/temperature/pause stacking and
//! boundary clamping, paragraph/line-break/semicolon/pronunciation preservation,
//! digital silence sample-count exactness, YAML config parsing, secret key redaction,
//! and offline request validation guards.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::path::PathBuf;

use secrecy::SecretString;
use tensa_index_tts::{
    core::config::{
        DurationFactor, EmotionVector, Language, SpeakerSource, SynthesisRequest, SynthesisText,
        Temperature, VoiceId,
    },
    director::{
        Director, DirectorConfig, DirectorError, ReadingStyle, control_ranges, plan_utterances,
        prepend_silence,
    },
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn base_request(script: &str) -> Result<SynthesisRequest, Box<dyn std::error::Error>> {
    Ok(SynthesisRequest::builder()
        .text(SynthesisText::new(script)?)
        .speaker(SpeakerSource::VoiceId(VoiceId::new("narrator")?))
        .build())
}

// ============================================================================
// Group A: `control_ranges` & Inline Directive Parsing (7 tests)
// ============================================================================

#[test]
fn director_e2e_control_ranges_empty_and_plain_utf8_scripts() -> TestResult {
    for script in [
        "",
        "plain ASCII prose",
        "中文段落，包含标点与数字2026。",
        "single [bracket] and ]reverse[ and [one] [two]",
        "emoji 🎙️🔊🎶 and CJK <行|hang2>",
    ] {
        assert!(
            control_ranges(script)?.is_empty(),
            "unexpected control range in {script:?}"
        );
    }
    Ok(())
}

#[test]
fn director_e2e_control_ranges_adjacent_and_multibyte_byte_offsets() -> TestResult {
    let script = "前缀[[pause=120]][[emo=calm:0.3]][[speed=1.05]]中文后[[reset]]";
    let ranges = control_ranges(script)?;
    let slices: Vec<&str> = ranges
        .iter()
        .map(|r| script.get(r.clone()).unwrap_or_default())
        .collect();
    assert_eq!(
        slices,
        vec![
            "[[pause=120]]",
            "[[emo=calm:0.3]]",
            "[[speed=1.05]]",
            "[[reset]]",
        ]
    );
    // Ranges are strictly ascending and non-overlapping.
    assert!(ranges.windows(2).all(|w| w[0].end <= w[1].start));
    assert_eq!(ranges[0].end, ranges[1].start);
    assert_eq!(ranges[1].end, ranges[2].start);
    Ok(())
}

#[test]
fn director_e2e_control_ranges_exact_256_byte_boundary_accept_and_257_reject() -> TestResult {
    let max_body = "a".repeat(256);
    let exact_ok = format!("x[[{max_body}]]y");
    let ranges = control_ranges(&exact_ok)?;
    assert_eq!(ranges.len(), 1);
    assert_eq!(&exact_ok[ranges[0].clone()], format!("[[{max_body}]]"));

    let too_long_body = "a".repeat(257);
    let over_limit = format!("x[[{too_long_body}]]y");
    assert!(matches!(
        control_ranges(&over_limit),
        Err(DirectorError::Invalid(_))
    ));

    // Empty control `[[]]` violates 1..=256 byte body requirement.
    assert!(matches!(
        control_ranges("x[[]]y"),
        Err(DirectorError::Invalid(_))
    ));
    Ok(())
}

#[test]
fn director_e2e_control_ranges_unclosed_and_nested_brackets() -> TestResult {
    // Unclosed tag at start, middle, or end fails.
    for bad in [
        "[[pause=100",
        "hello [[speed=1.0",
        "ok[[reset]] trailing [[",
    ] {
        assert!(
            matches!(control_ranges(bad), Err(DirectorError::Invalid(_))),
            "expected error for {bad:?}"
        );
    }

    // Nested `[[outer[[inner]]tail]]`: outer control captures `outer[[inner`, leaving stray `]]`,
    // which is rejected by `plan_utterances` as an unknown control.
    let nested = "一[[pause=100[[speed=1.0]]200]]二";
    let ranges = control_ranges(nested)?;
    assert_eq!(ranges.len(), 1);
    assert!(plan_utterances(&base_request(nested)?, 300).is_err());
    Ok(())
}

#[test]
fn director_e2e_control_ranges_xss_sql_and_shell_payloads_rejected_by_planner() -> TestResult {
    // Hostile payloads inside controls are rejected cleanly.
    for hostile in [
        "你好[[voice=<script>alert(1)</script>]]世界",
        "你好[[emo='; DROP TABLE voices;--]]世界",
        "你好[[lang=$(rm -rf /)]]世界",
        "你好[[<img src=x onerror=alert(1)>]]世界",
    ] {
        assert!(
            matches!(
                plan_utterances(&base_request(hostile)?, 400),
                Err(DirectorError::Invalid(_) | DirectorError::Speech(_))
            ),
            "expected rejection for {hostile:?}"
        );
    }

    // Plain text outside controls is passed through as data without executing anything.
    let data_text = "<script>alert(1)</script> OR 1=1";
    let plan = plan_utterances(&base_request(data_text)?, 400)?;
    assert_eq!(plan.utterances.len(), 1);
    assert_eq!(plan.utterances[0].request.text.as_str(), data_text);
    Ok(())
}

#[test]
fn director_e2e_control_ranges_leading_and_trailing_controls() -> TestResult {
    let script = "[[voice=host_a]][[lang=en]]Hello world.[[reset]]";
    let plan = plan_utterances(&base_request(script)?, 300)?;
    assert_eq!(plan.controls.len(), 3);
    assert_eq!(plan.utterances.len(), 1);
    assert_eq!(plan.utterances[0].request.text.as_str(), "Hello world.");
    assert_eq!(plan.utterances[0].request.language, Language::En);
    assert_eq!(
        plan.utterances[0].request.speaker,
        SpeakerSource::VoiceId(VoiceId::new("host_a")?)
    );
    Ok(())
}

#[test]
fn director_e2e_control_ranges_zero_ms_trailing_pause_allowed_nonzero_rejected() -> TestResult {
    let ok_zero = plan_utterances(&base_request("你好。[[pause=0]]")?, 300)?;
    assert_eq!(ok_zero.utterances.len(), 1);
    assert_eq!(ok_zero.utterances[0].request.text.as_str(), "你好。");

    let err_nonzero = plan_utterances(&base_request("你好。[[pause=1]]")?, 300);
    assert!(matches!(err_nonzero, Err(DirectorError::Invalid(_))));
    Ok(())
}

// ============================================================================
// Group B: Multi-Speaker / Voice Switching & Language Switching (5 tests)
// ============================================================================

#[test]
fn director_e2e_multi_voice_dialogue_switching_and_reset_restores_reference_audio() -> TestResult {
    let ref_path = PathBuf::from("/tmp/base_speaker.wav");
    let script =
        "旁白开场。[[voice=alice_01]]你好！[[voice=bob-02]]很高兴认识你。[[reset]]旁白结束。";
    let base = SynthesisRequest::builder()
        .text(SynthesisText::new(script)?)
        .speaker(SpeakerSource::ReferenceAudio(ref_path.clone()))
        .build();

    let plan = plan_utterances(&base, 500)?;
    assert_eq!(plan.utterances.len(), 4);
    assert_eq!(
        plan.utterances[0].request.speaker,
        SpeakerSource::ReferenceAudio(ref_path.clone())
    );
    assert_eq!(
        plan.utterances[1].request.speaker,
        SpeakerSource::VoiceId(VoiceId::new("alice_01")?)
    );
    assert_eq!(
        plan.utterances[2].request.speaker,
        SpeakerSource::VoiceId(VoiceId::new("bob-02")?)
    );
    assert_eq!(
        plan.utterances[3].request.speaker,
        SpeakerSource::ReferenceAudio(ref_path)
    );
    Ok(())
}

#[test]
fn director_e2e_multi_voice_dialogue_preserves_other_active_controls() -> TestResult {
    let script = "[[emo=sad:0.4]][[temp=0.65]][[speed=0.85]][[lang=en]][[voice=spk_a]]Line \
                  one.[[voice=spk_b]]Line two.";
    let plan = plan_utterances(&base_request(script)?, 300)?;
    assert_eq!(plan.utterances.len(), 2);

    let u0 = &plan.utterances[0].request;
    let u1 = &plan.utterances[1].request;
    assert_eq!(u0.speaker, SpeakerSource::VoiceId(VoiceId::new("spk_a")?));
    assert_eq!(u1.speaker, SpeakerSource::VoiceId(VoiceId::new("spk_b")?));
    // Switching voice must not clobber active emo, temp, speed, or lang.
    assert_eq!(u0.emo_vector, u1.emo_vector);
    assert_eq!(u0.sampling.temperature, u1.sampling.temperature);
    assert_eq!(u0.cfm.duration_factor, u1.cfm.duration_factor);
    assert_eq!(u0.language, u1.language);
    Ok(())
}

#[test]
fn director_e2e_voice_id_charset_and_length_guards_in_controls() -> TestResult {
    let max_id = "A_z-09".repeat(10) + "abcd";
    assert_eq!(max_id.len(), 64);
    let ok_script = format!("[[voice={max_id}]]hello");
    let plan = plan_utterances(&base_request(&ok_script)?, 300)?;
    assert_eq!(
        plan.utterances[0].request.speaker,
        SpeakerSource::VoiceId(VoiceId::new(max_id)?)
    );

    let too_long = "v".repeat(65);
    for bad in [
        format!("[[voice={too_long}]]hello"),
        "[[voice=]]hello".to_owned(),
        "[[voice=../passwd]]hello".to_owned(),
        "[[voice=dir/file]]hello".to_owned(),
        "[[voice=a b]]hello".to_owned(),
        "[[voice=中文]]hello".to_owned(),
        "[[voice=spk.wav]]hello".to_owned(),
    ] {
        assert!(
            plan_utterances(&base_request(&bad)?, 300).is_err(),
            "expected VoiceId rejection for {bad:?}"
        );
    }
    Ok(())
}

#[test]
fn director_e2e_all_supported_language_codes_and_aliases() -> TestResult {
    let pairs = [
        ("en", Language::En),
        ("english", Language::En),
        ("zh", Language::Zh),
        ("chinese", Language::Zh),
        ("es", Language::Es),
        ("spanish", Language::Es),
        ("ja", Language::Ja),
        ("japanese", Language::Ja),
        ("ar", Language::Ar),
        ("arabic", Language::Ar),
        ("yue", Language::Yue),
        ("cantonese", Language::Yue),
        ("zh/en", Language::ZhEn),
        ("zhen", Language::ZhEn),
        ("en/zh", Language::ZhEn),
        ("common", Language::Common),
    ];
    let mut script = String::new();
    for (idx, (code, _)) in pairs.iter().enumerate() {
        script.push_str(&format!("[[lang={code}]]u{idx}."));
    }
    let plan = plan_utterances(&base_request(&script)?, 200)?;
    assert_eq!(plan.utterances.len(), pairs.len());
    for (utt, &(code, expected)) in plan.utterances.iter().zip(&pairs) {
        assert_eq!(
            utt.request.language, expected,
            "language mismatch for {code}"
        );
    }
    Ok(())
}

#[test]
fn director_e2e_language_invalid_and_oversized_rejected() -> TestResult {
    let long_lang = "a".repeat(33);
    for bad in [
        "[[lang=]]hi".to_owned(),
        "[[lang=fr]]hi".to_owned(),
        "[[lang=de]]hi".to_owned(),
        format!("[[lang={long_lang}]]hi"),
    ] {
        assert!(
            plan_utterances(&base_request(&bad)?, 200).is_err(),
            "expected lang rejection for {bad:?}"
        );
    }
    Ok(())
}

// ============================================================================
// Group C: `[[emo=...]]` 8-Class Combinations, Aliases, Clamping & Reset (6 tests)
// ============================================================================

#[test]
fn director_e2e_emo_all_eight_english_canonical_classes() -> TestResult {
    let script = concat!(
        "[[emo=happy:0.11]]a",
        "[[emo=angry:0.22]]b",
        "[[emo=sad:0.33]]c",
        "[[emo=afraid:0.44]]d",
        "[[emo=disgusted:0.55]]e",
        "[[emo=melancholic:0.66]]f",
        "[[emo=surprised:0.77]]g",
        "[[emo=calm:0.88]]h",
    );
    let plan = plan_utterances(&base_request(script)?, 200)?;
    assert_eq!(plan.utterances.len(), 8);
    let expected = [0.11_f32, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77, 0.88];
    for (idx, (utt, &weight)) in plan.utterances.iter().zip(&expected).enumerate() {
        let vec = utt.request.emo_vector.ok_or("missing emo_vector")?;
        let arr = vec.as_array();
        for (slot, &val) in arr.iter().enumerate() {
            let target = if slot == idx { weight } else { 0.0 };
            assert!(
                (val - target).abs() < 1e-6,
                "class {idx} slot {slot}: got {val}, expected {target}"
            );
        }
    }
    Ok(())
}

#[test]
fn director_e2e_emo_chinese_and_english_synonym_aliases() -> TestResult {
    let cases = [
        ("joy:0.4", 0usize, 0.4_f32),
        ("欢快:0.5", 0, 0.5),
        ("anger:0.3", 1, 0.3),
        ("激愤:0.45", 1, 0.45),
        ("sadness:0.25", 2, 0.25),
        ("哀伤:0.35", 2, 0.35),
        ("fear:0.5", 3, 0.5),
        ("惊恐:0.4", 3, 0.4),
        ("disgust:0.2", 4, 0.2),
        ("厌恶:0.3", 4, 0.3),
        ("wistful:0.4", 5, 0.4),
        ("惆怅:0.5", 5, 0.5),
        ("surprise:0.6", 6, 0.6),
        ("惊叹:0.7", 6, 0.7),
        ("serene:0.35", 7, 0.35),
        ("舒缓:0.55", 7, 0.55),
    ];
    for (spec, idx, expected) in cases {
        let script = format!("[[emo={spec}]]句。");
        let plan = plan_utterances(&base_request(&script)?, 200)?;
        let emo = plan.utterances[0]
            .request
            .emo_vector
            .ok_or("expected emo")?;
        assert!(
            (emo.as_array()[idx] - expected).abs() < 1e-6,
            "alias {spec} failed"
        );
    }
    Ok(())
}

#[test]
fn director_e2e_emo_separators_fullwidth_and_equals_syntax() -> TestResult {
    let script = "[[emo=高兴：0.3，愤怒=0.2、悲伤:0.1；平静：0.4]]多分隔符。";
    let plan = plan_utterances(&base_request(script)?, 200)?;
    let emo = plan.utterances[0]
        .request
        .emo_vector
        .ok_or("expected emo")?;
    assert!((emo.happy - 0.3).abs() < 1e-6);
    assert!((emo.angry - 0.2).abs() < 1e-6);
    assert!((emo.sad - 0.1).abs() < 1e-6);
    assert!((emo.calm - 0.4).abs() < 1e-6);
    Ok(())
}

#[test]
fn director_e2e_emo_reset_keywords_and_all_zero_vector_clears_emotion() -> TestResult {
    for reset_kw in [
        "none",
        "default",
        "reset",
        "无",
        "默认",
        "0,0,0,0,0,0,0,0",
        "happy:0.0",
    ] {
        let script = format!("[[emo=happy:0.7]]第一句。[[emo={reset_kw}]]第二句。");
        let plan = plan_utterances(&base_request(&script)?, 200)?;
        assert!(plan.utterances[0].request.emo_vector.is_some());
        assert!(
            plan.utterances[1].request.emo_vector.is_none(),
            "reset keyword {reset_kw:?} did not clear emo_vector"
        );
    }
    Ok(())
}

#[test]
fn director_e2e_emo_duplicate_key_last_write_wins_and_boundary_weights() -> TestResult {
    let script = "[[emo=happy:0.2,happy:0.8,calm:1.0,sad:0.0]]测试。";
    let plan = plan_utterances(&base_request(script)?, 200)?;
    let emo = plan.utterances[0]
        .request
        .emo_vector
        .ok_or("expected emo")?;
    assert!((emo.happy - 0.8).abs() < 1e-6);
    assert!((emo.calm - 1.0).abs() < 1e-6);
    assert!((emo.sad - 0.0).abs() < 1e-6);

    for bad in [
        "[[emo=happy:-0.01]]x",
        "[[emo=happy:1.001]]x",
        "[[emo=happy:NaN]]x",
        "[[emo=happy:inf]]x",
        "[[emo=0,0,0,0,0,0,0]]x",
        "[[emo=0,0,0,0,0,0,0,0,0]]x",
    ] {
        assert!(
            plan_utterances(&base_request(bad)?, 200).is_err(),
            "expected error for {bad:?}"
        );
    }
    Ok(())
}

#[test]
fn director_e2e_emo_persists_across_paragraphs_until_overridden_or_reset() -> TestResult {
    let script = "[[emo=melancholic:0.45]]第一段。\n\n第二段。\n\n[[emo=happy:0.3]]第三段。";
    let plan = plan_utterances(&base_request(script)?, 500)?;
    assert_eq!(plan.utterances.len(), 3);
    assert_eq!(
        plan.utterances[0].request.emo_vector,
        Some(EmotionVector::new([
            0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 0.0, 0.0
        ])?)
    );
    assert_eq!(
        plan.utterances[1].request.emo_vector,
        plan.utterances[0].request.emo_vector
    );
    assert_eq!(plan.utterances[1].pause_before_ms, 500);
    assert_eq!(
        plan.utterances[2].request.emo_vector,
        Some(EmotionVector::new([
            0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ])?)
    );
    Ok(())
}

// ============================================================================
// Group D: `[[speed=...]]`, `[[temp=...]]`, `[[pause=...]]` Stacking & Bounds (7 tests)
// ============================================================================

#[test]
fn director_e2e_speed_is_relative_to_base_not_cumulative_stacking() -> TestResult {
    let mut base = base_request("一。[[speed=0.5]]二。[[speed=2.0]]三。")?;
    base.cfm.duration_factor = DurationFactor::new(1.0)?;
    let plan = plan_utterances(&base, 200)?;

    // First utterance uses base duration 1.0.
    assert!((plan.utterances[0].request.cfm.duration_factor.get() - 1.0).abs() < 1e-6);
    // Second utterance: base(1.0) / 0.5 = 2.0.
    assert!((plan.utterances[1].request.cfm.duration_factor.get() - 2.0).abs() < 1e-6);
    // Third utterance: base(1.0) / 2.0 = 0.5 (NOT 2.0 / 2.0 = 1.0).
    assert!((plan.utterances[2].request.cfm.duration_factor.get() - 0.5).abs() < 1e-6);
    Ok(())
}

#[test]
fn director_e2e_speed_exact_bounds_and_clamping_both_ends() -> TestResult {
    let mut slow_base = base_request("[[speed=0.25]]慢。")?;
    slow_base.cfm.duration_factor = DurationFactor::new(3.0)?;
    let slow_plan = plan_utterances(&slow_base, 200)?;
    // 3.0 / 0.25 = 12.0 -> clamped to upper bound 4.0.
    assert!((slow_plan.utterances[0].request.cfm.duration_factor.get() - 4.0).abs() < 1e-6);

    let mut fast_base = base_request("[[speed=4.0]]快。")?;
    fast_base.cfm.duration_factor = DurationFactor::new(0.4)?;
    let fast_plan = plan_utterances(&fast_base, 200)?;
    // 0.4 / 4.0 = 0.1 -> clamped to lower bound 0.25.
    assert!((fast_plan.utterances[0].request.cfm.duration_factor.get() - 0.25).abs() < 1e-6);

    for bad in [
        "[[speed=0.0]]x",
        "[[speed=-0.5]]x",
        "[[speed=0.249]]x",
        "[[speed=4.001]]x",
        "[[speed=NaN]]x",
        "[[speed=-inf]]x",
    ] {
        assert!(plan_utterances(&base_request(bad)?, 200).is_err());
    }
    Ok(())
}

#[test]
fn director_e2e_temperature_and_temp_alias_exact_bounds() -> TestResult {
    let script = "[[temp=0.05]]冷。[[temperature=2.0]]热。";
    let plan = plan_utterances(&base_request(script)?, 200)?;
    assert_eq!(plan.utterances.len(), 2);
    assert!((plan.utterances[0].request.sampling.temperature.get() - 0.05).abs() < 1e-6);
    assert!((plan.utterances[1].request.sampling.temperature.get() - 2.0).abs() < 1e-6);

    for bad in [
        "[[temp=0.049]]x",
        "[[temperature=2.001]]x",
        "[[temp=NaN]]x",
        "[[temp=inf]]x",
        "[[temp=]]x",
    ] {
        assert!(plan_utterances(&base_request(bad)?, 200).is_err());
    }
    Ok(())
}

#[test]
fn director_e2e_pause_ms_suffix_exact_bounds_and_overwrite_semantics() -> TestResult {
    let script = "一。[[pause=200]][[pause=5000ms]]二。[[pause=0ms]]三。";
    let plan = plan_utterances(&base_request(script)?, 600)?;
    assert_eq!(plan.utterances.len(), 3);
    assert_eq!(plan.utterances[0].pause_before_ms, 0);
    // Consecutive pauses overwrite; last pause wins.
    assert_eq!(plan.utterances[1].pause_before_ms, 5000);
    assert_eq!(plan.utterances[2].pause_before_ms, 0);

    for bad in [
        "一[[pause=5001]]二",
        "一[[pause=5001ms]]二",
        "一[[pause=1s]]二",
        "一[[pause=-10]]二",
        "一[[pause=1.5]]二",
    ] {
        assert!(plan_utterances(&base_request(bad)?, 200).is_err());
    }
    Ok(())
}

#[test]
fn director_e2e_pause_overrides_blank_line_paragraph_pause() -> TestResult {
    let script = "第一段。\n\n[[pause=150]]第二段。\n\n[[pause=0]]第三段。";
    let plan = plan_utterances(&base_request(script)?, 900)?;
    assert_eq!(plan.utterances.len(), 3);
    assert_eq!(plan.utterances[0].pause_before_ms, 0);
    assert_eq!(plan.utterances[1].pause_before_ms, 150);
    assert_eq!(plan.utterances[2].pause_before_ms, 0);
    Ok(())
}

#[test]
fn director_e2e_reset_restores_base_params_without_clearing_pending_pause() -> TestResult {
    let mut base = base_request(
        "[[emo=angry:0.7]][[temp=1.4]][[speed=1.5]]怒。[[pause=420]][[reset]]回归平静。",
    )?;
    base.sampling.temperature = Temperature::new(0.75)?;
    let plan = plan_utterances(&base, 600)?;
    assert_eq!(plan.utterances.len(), 2);

    let second = &plan.utterances[1];
    assert_eq!(second.pause_before_ms, 420);
    assert!(second.request.emo_vector.is_none());
    assert!((second.request.sampling.temperature.get() - 0.75).abs() < 1e-6);
    assert_eq!(second.request.cfm.duration_factor, base.cfm.duration_factor);
    Ok(())
}

#[test]
fn director_e2e_max_128_utterances_accepted_129_rejected() -> TestResult {
    let ok_paras = (0..128)
        .map(|i| format!("p{i}"))
        .collect::<Vec<_>>()
        .join("\n\n");
    let plan = plan_utterances(&base_request(&ok_paras)?, 100)?;
    assert_eq!(plan.utterances.len(), 128);
    assert_eq!(plan.utterances[0].pause_before_ms, 0);
    assert_eq!(plan.utterances[127].pause_before_ms, 100);

    let over_paras = (0..129)
        .map(|i| format!("p{i}"))
        .collect::<Vec<_>>()
        .join("\n\n");
    assert!(matches!(
        plan_utterances(&base_request(&over_paras)?, 100),
        Err(DirectorError::Invalid(_))
    ));

    // Also verify 128 vs 129 utterances created via inline control splits.
    let ok_inline = (0..128)
        .map(|i| format!("[[temp=0.8]]u{i}"))
        .collect::<String>();
    assert_eq!(
        plan_utterances(&base_request(&ok_inline)?, 100)?
            .utterances
            .len(),
        128
    );

    let over_inline = (0..129)
        .map(|i| format!("[[temp=0.8]]u{i}"))
        .collect::<String>();
    assert!(plan_utterances(&base_request(&over_inline)?, 100).is_err());
    Ok(())
}

// ============================================================================
// Group E: Paragraph / Line-Break / Punctuation Rules & Source Spans (5 tests)
// ============================================================================

#[test]
fn director_e2e_single_newline_joins_with_comma_unless_punctuated() -> TestResult {
    let script = "无标点行\n逗号行，\n句号行。\n感叹行！\n问号行？\n省略行…\n冒号行：\nEnglish, \
                  \nNext.\nTail";
    let plan = plan_utterances(&base_request(script)?, 400)?;
    assert_eq!(plan.utterances.len(), 1);
    assert_eq!(
        plan.utterances[0].request.text.as_str(),
        "无标点行， 逗号行， 句号行。 感叹行！ 问号行？ 省略行… 冒号行： English, Next. Tail"
    );
    Ok(())
}

#[test]
fn director_e2e_semicolon_at_line_end_promoted_to_cjk_period_but_midline_kept() -> TestResult {
    let script = "前半;中段；\n第二行;\n第三行；";
    let plan = plan_utterances(&base_request(script)?, 300)?;
    assert_eq!(plan.utterances.len(), 1);
    // Line 1 ends with '；' -> promoted to '。', mid-line ';' kept.
    // Line 2 ends with ';' -> promoted to '。'.
    // Final line ends with '；' (no next line in paragraph) -> preserved as-is.
    assert_eq!(
        plan.utterances[0].request.text.as_str(),
        "前半;中段。 第二行。 第三行；"
    );
    Ok(())
}

#[test]
fn director_e2e_blank_lines_whitespace_only_lines_and_crlf_source_ranges() -> TestResult {
    let script = "  第一段第一行\r\n  第一段第二行  \r\n   \r\n\t\r\n  第二段。  ";
    let plan = plan_utterances(&base_request(script)?, 650)?;
    assert_eq!(plan.utterances.len(), 2);
    assert_eq!(
        plan.utterances[0].request.text.as_str(),
        "第一段第一行， 第一段第二行"
    );
    assert_eq!(
        &script[plan.utterances[0].source.clone()],
        "第一段第一行\r\n  第一段第二行"
    );
    assert_eq!(plan.utterances[1].request.text.as_str(), "第二段。");
    assert_eq!(&script[plan.utterances[1].source.clone()], "第二段。");
    assert_eq!(plan.utterances[1].pause_before_ms, 650);
    Ok(())
}

#[test]
fn director_e2e_pronunciation_tags_preserved_across_controls_and_line_joins() -> TestResult {
    let script = "<行|hang2>业报告\n[[emo=calm:0.3]]<read|R EH1 D> and <明日|あした>";
    let plan = plan_utterances(&base_request(script)?, 300)?;
    assert_eq!(plan.utterances.len(), 2);
    assert_eq!(plan.utterances[0].request.text.as_str(), "<行|hang2>业报告");
    assert_eq!(
        plan.utterances[1].request.text.as_str(),
        "<read|R EH1 D> and <明日|あした>"
    );
    Ok(())
}

#[test]
fn director_e2e_paragraph_pause_zero_and_max_5000_boundaries() -> TestResult {
    let base = base_request("段一。\n\n段二。")?;
    let p0 = plan_utterances(&base, 0)?;
    assert_eq!(p0.utterances[1].pause_before_ms, 0);

    let p5000 = plan_utterances(&base, 5000)?;
    assert_eq!(p5000.utterances[1].pause_before_ms, 5000);

    assert!(matches!(
        plan_utterances(&base, 5001),
        Err(DirectorError::Invalid(_))
    ));
    Ok(())
}

// ============================================================================
// Group F: `prepend_silence` Exact Sample Counts & Guards (4 tests)
// ============================================================================

#[test]
fn director_e2e_prepend_silence_exact_samples_across_all_standard_rates() -> TestResult {
    for sr in [8_000_u32, 16_000, 22_050, 24_000, 44_100, 48_000] {
        for ms in [0_u32, 100, 250, 1_000, 5_000] {
            let expected_zeros = (u64::from(sr) * u64::from(ms) / 1000) as usize;
            let tail = [1_234_i16, -5_678, 32_767, -32_768];
            let mut pcm = tail.to_vec();
            prepend_silence(&mut pcm, sr, ms)?;
            assert_eq!(
                pcm.len(),
                expected_zeros + tail.len(),
                "sr={sr} ms={ms} len mismatch"
            );
            assert!(pcm[..expected_zeros].iter().all(|&s| s == 0));
            assert_eq!(&pcm[expected_zeros..], &tail);
        }
    }
    Ok(())
}

#[test]
fn director_e2e_prepend_silence_empty_pcm_produces_pure_silence() -> TestResult {
    let mut pcm: Vec<i16> = Vec::new();
    prepend_silence(&mut pcm, 24_000, 350)?;
    assert_eq!(pcm.len(), 8_400);
    assert!(pcm.iter().all(|&s| s == 0));
    Ok(())
}

#[test]
fn director_e2e_prepend_silence_rejects_out_of_bounds_rate_and_duration() {
    let mut pcm = vec![1_i16, 2, 3];
    for (sr, ms) in [
        (0_u32, 100_u32),
        (7_999, 100),
        (48_001, 100),
        (22_050, 5_001),
        (48_000, u32::MAX),
    ] {
        assert!(
            matches!(
                prepend_silence(&mut pcm, sr, ms),
                Err(DirectorError::Invalid(_))
            ),
            "expected error for sr={sr} ms={ms}"
        );
    }
    // Original buffer untouched on error.
    assert_eq!(pcm, vec![1, 2, 3]);
}

#[test]
fn director_e2e_prepend_silence_integer_truncation_submillisecond() -> TestResult {
    let mut pcm = vec![99_i16];
    // 22050 * 1 / 1000 = 22 (exact floor division)
    prepend_silence(&mut pcm, 22_050, 1)?;
    assert_eq!(pcm.len(), 23);
    assert!(pcm[..22].iter().all(|&s| s == 0));
    assert_eq!(pcm[22], 99);
    Ok(())
}

// ============================================================================
// Group G: `DirectorConfig`, `ReadingStyle`, `Director` & Offline Validation (6 tests)
// ============================================================================

#[tokio::test]
async fn director_e2e_config_defaults_and_yaml_boundary_values() -> TestResult {
    let def = DirectorConfig::default();
    assert_eq!(def.model, "deepseek-flash");
    assert_eq!(def.timeout_secs, 30);
    assert_eq!(def.max_tokens, 4096);

    let dir = tempfile::tempdir()?;
    let min_yaml = dir.path().join("min.yaml");
    std::fs::write(&min_yaml, "model: a\ntimeoutSecs: 1\nmaxTokens: 256\n")?;
    let min_cfg = DirectorConfig::from_yaml_file(&min_yaml).await?;
    assert_eq!(min_cfg.model, "a");
    assert_eq!(min_cfg.timeout_secs, 1);
    assert_eq!(min_cfg.max_tokens, 256);

    let max_model = "M_0-9.".repeat(21) + "ab";
    assert_eq!(max_model.len(), 128);
    let max_yaml = dir.path().join("max.yaml");
    std::fs::write(
        &max_yaml,
        format!("model: {max_model}\ntimeoutSecs: 120\nmaxTokens: 8192\n"),
    )?;
    let max_cfg = DirectorConfig::from_yaml_file(&max_yaml).await?;
    assert_eq!(max_cfg.model, max_model);
    assert_eq!(max_cfg.timeout_secs, 120);
    assert_eq!(max_cfg.max_tokens, 8192);

    // Partial YAML fills missing fields with defaults.
    let partial = dir.path().join("partial.yaml");
    std::fs::write(&partial, "timeoutSecs: 15\n")?;
    let part_cfg = DirectorConfig::from_yaml_file(&partial).await?;
    assert_eq!(part_cfg.model, "deepseek-flash");
    assert_eq!(part_cfg.timeout_secs, 15);
    assert_eq!(part_cfg.max_tokens, 4096);
    Ok(())
}

#[tokio::test]
async fn director_e2e_config_yaml_rejects_invalid_model_chars_length_and_oversized_file()
-> TestResult {
    let dir = tempfile::tempdir()?;

    // Missing file returns DirectorError::Io.
    let missing = dir.path().join("does_not_exist.yaml");
    assert!(matches!(
        DirectorConfig::from_yaml_file(&missing).await,
        Err(DirectorError::Io(_))
    ));

    // Syntax error returns DirectorError::Config.
    let syntax_err = dir.path().join("syntax.yaml");
    std::fs::write(&syntax_err, "model: [unclosed\n")?;
    assert!(matches!(
        DirectorConfig::from_yaml_file(&syntax_err).await,
        Err(DirectorError::Config { .. })
    ));

    // >64 KiB file rejected before YAML deserialization.
    let huge = dir.path().join("huge.yaml");
    std::fs::write(&huge, format!("model: ok\n# {}\n", "x".repeat(66_000)))?;
    assert!(matches!(
        DirectorConfig::from_yaml_file(&huge).await,
        Err(DirectorError::Invalid(_))
    ));

    // Invalid model/timeout/maxTokens values rejected.
    let long_model = "m".repeat(129);
    for (idx, body) in [
        "model: \"\"\n".to_owned(),
        format!("model: {long_model}\n"),
        "model: bad/model\n".to_owned(),
        "model: bad model\n".to_owned(),
        "timeoutSecs: 0\n".to_owned(),
        "timeoutSecs: 121\n".to_owned(),
        "maxTokens: 255\n".to_owned(),
        "maxTokens: 8193\n".to_owned(),
    ]
    .into_iter()
    .enumerate()
    {
        let p = dir.path().join(format!("invalid_{idx}.yaml"));
        std::fs::write(&p, &body)?;
        assert!(
            matches!(
                DirectorConfig::from_yaml_file(&p).await,
                Err(DirectorError::Invalid(_))
            ),
            "expected Invalid for YAML {body:?}"
        );
    }
    Ok(())
}

#[test]
fn director_e2e_reading_style_serde_camel_case_and_json_schema() -> TestResult {
    assert_eq!(ReadingStyle::default(), ReadingStyle::Natural);
    assert_eq!(
        serde_json::to_string(&ReadingStyle::Natural)?,
        "\"natural\""
    );
    assert_eq!(serde_json::to_string(&ReadingStyle::Poetry)?, "\"poetry\"");
    assert_eq!(
        serde_json::from_str::<ReadingStyle>("\"natural\"")?,
        ReadingStyle::Natural
    );
    assert_eq!(
        serde_json::from_str::<ReadingStyle>("\"poetry\"")?,
        ReadingStyle::Poetry
    );
    assert!(serde_json::from_str::<ReadingStyle>("\"dramatic\"").is_err());

    let schema = schemars::schema_for!(ReadingStyle);
    let schema_json = serde_json::to_string(&schema)?;
    assert!(schema_json.contains("natural"));
    assert!(schema_json.contains("poetry"));
    Ok(())
}

#[test]
fn director_e2e_director_new_key_validation_and_debug_redaction() -> TestResult {
    // Exact 512-byte ASCII graphic key succeeds and is redacted in Debug.
    let secret_512 = format!("sk-{}", "A9!@#$_+-=".repeat(50) + "123456789");
    assert_eq!(secret_512.len(), 512);
    let director = Director::new(
        DirectorConfig::default(),
        SecretString::from(secret_512.clone()),
    )?;
    let dbg = format!("{director:?}");
    assert!(!dbg.contains(&secret_512));
    assert!(!dbg.contains("sk-A9"));

    // Invalid keys return DirectorError::MissingKey.
    for bad_key in [
        String::new(),
        "k".repeat(513),
        "sk-with space".to_owned(),
        "sk-with\nnewline".to_owned(),
        "sk-with\ttab".to_owned(),
        "sk-with\0nul".to_owned(),
        "sk-中文key".to_owned(),
    ] {
        assert!(
            matches!(
                Director::new(DirectorConfig::default(), SecretString::from(bad_key)),
                Err(DirectorError::MissingKey)
            ),
            "expected MissingKey error"
        );
    }
    Ok(())
}

#[test]
fn director_e2e_director_new_validates_config_and_error_display_safe() {
    let mut bad_cfg = DirectorConfig::default();
    bad_cfg.timeout_secs = 0;
    assert!(matches!(
        Director::new(bad_cfg, SecretString::from("sk-valid-key")),
        Err(DirectorError::Invalid(_))
    ));

    let mut bad_model = DirectorConfig::default();
    bad_model.model = "bad model!".to_owned();
    assert!(matches!(
        Director::new(bad_model, SecretString::from("sk-valid-key")),
        Err(DirectorError::Invalid(_))
    ));

    assert!(
        DirectorError::MissingKey
            .to_string()
            .contains("DEEPSEEK_API_KEY")
    );
    assert_eq!(
        DirectorError::Provider(429).to_string(),
        "annotation provider returned HTTP 429"
    );
}

#[tokio::test]
async fn director_e2e_director_offline_guards_byte_cap_unit_cap_and_brief_cap() -> TestResult {
    let director = Director::new(
        DirectorConfig::default(),
        SecretString::from("sk-offline-guard-key"),
    )?;

    // Total bytes across units exceeding 16,384 rejected locally.
    let big_a = "a".repeat(8_200);
    let big_b = "b".repeat(8_185);
    assert!(matches!(
        director
            .direct_units(&[&big_a, &big_b], ReadingStyle::Natural, None)
            .await,
        Err(DirectorError::Invalid(_))
    ));

    // Brief with NUL byte rejected locally.
    assert!(matches!(
        director
            .direct_units(&["有效文本"], ReadingStyle::Natural, Some("tone\0bad"))
            .await,
        Err(DirectorError::Invalid(_))
    ));

    // Brief exceeding 1,024 bytes rejected locally.
    let long_brief = "z".repeat(1_025);
    assert!(matches!(
        director
            .direct_units(&["有效文本"], ReadingStyle::Poetry, Some(&long_brief))
            .await,
        Err(DirectorError::Invalid(_))
    ));

    // `annotate` local guards: whitespace-only, NUL byte, >16,384 bytes, >128 paragraphs, >128
    // poetry couplets.
    let over_bytes = "x".repeat(16_385);
    let over_paras = "段。\n\n".repeat(129);
    let over_couplets = "句。\n".repeat(129);
    for bad in ["   \n\t ", "abc\0def", &over_bytes, &over_paras] {
        assert!(
            matches!(
                director.annotate(bad, false).await,
                Err(DirectorError::Invalid(_))
            ),
            "expected offline annotate reject"
        );
    }
    assert!(matches!(
        director.annotate(&over_couplets, true).await,
        Err(DirectorError::Invalid(_))
    ));
    Ok(())
}
