//! Adversarial inline control parsing, boundary numeric validation, multilingual zero-loss
//! splitting, 500-segment stress/determinism, and serialization E2E tests for
//! `index-tts-rs-director` (Domain D52 of `clade:VP-50`, strictly orthogonal to
//! `index_tts_director_e2e.rs`).

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::{fs, time::Instant};

use secrecy::SecretString;
use tensa_index_tts::{
    core::config::{
        DurationFactor, EmotionVector, SpeakerSource, SynthesisRequest, SynthesisText, VoiceId,
    },
    director::{
        Director, DirectorConfig, DirectorError, ReadingStyle, control_ranges, plan_utterances,
        prepend_silence,
    },
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn base_req(script: &str) -> Result<SynthesisRequest, Box<dyn std::error::Error>> {
    Ok(SynthesisRequest::builder()
        .text(SynthesisText::new(script)?)
        .speaker(SpeakerSource::VoiceId(VoiceId::new("speaker_01")?))
        .build())
}

#[test]
fn adv_director_empty_and_whitespace_only_tag_bodies_rejected() -> TestResult {
    // Empty tag body fails at control_ranges.
    assert!(matches!(
        control_ranges("a[[]]b"),
        Err(DirectorError::Invalid(_))
    ));

    // Whitespace-only or empty value bodies fail in plan_utterances.
    for bad in [
        "a[[ ]]b",
        "a[[\t\n]]b",
        "a[[=]]b",
        "a[[=1.0]]b",
        "a[[speed=]]b",
        "a[[pause=]]b",
        "a[[emo=]]b",
        "a[[temp=]]b",
        "a[[temperature=]]b",
        "a[[lang=]]b",
        "a[[voice=]]b",
    ] {
        assert!(
            plan_utterances(&base_req(bad)?, 400).is_err(),
            "expected rejection for malformed tag {bad:?}"
        );
    }
    Ok(())
}

#[test]
fn adv_director_overlapping_and_triple_bracket_sequences() -> TestResult {
    // `[[[pause=100]]]` -> first `[[` starts tag with body `[pause=100` (invalid command),
    // leaving trailing `]`.
    assert!(plan_utterances(&base_req("甲[[[pause=100]]]乙")?, 300).is_err());
    assert!(plan_utterances(&base_req("甲[[[[reset]]]]乙")?, 300).is_err());

    // Valid tag immediately followed by a stray single `]`: `]` becomes spoken text!
    let plan = plan_utterances(&base_req("甲[[pause=100]]]乙")?, 300)?;
    assert_eq!(plan.controls.len(), 1);
    assert_eq!(plan.utterances.len(), 2);
    assert_eq!(plan.utterances[1].request.text.as_str(), "]乙");
    assert_eq!(plan.utterances[1].pause_before_ms, 100);

    // Stray single brackets outside controls are harmless spoken text.
    let single = plan_utterances(&base_req("]甲[[reset]]乙[")?, 300)?;
    assert_eq!(single.utterances.len(), 2);
    assert_eq!(single.utterances[0].request.text.as_str(), "]甲");
    assert_eq!(single.utterances[1].request.text.as_str(), "乙[");
    Ok(())
}

#[test]
fn adv_director_deeply_nested_and_interleaved_malformed_tags() -> TestResult {
    for bad in [
        "一[[emo=calm:0.2[[speed=1.0]]]]二",
        "一[[pause=[[pause=100]]]]二",
        "一[[reset]][[unclosed",
        "一[[pause=100\n]]二",
        "[[speed=1.0",
        "[[",
    ] {
        assert!(
            plan_utterances(&base_req(bad)?, 300).is_err(),
            "expected rejection for nested/malformed tag {bad:?}"
        );
    }
    Ok(())
}

#[test]
fn adv_director_oversized_multibyte_utf8_256_vs_257_tag_boundary() -> TestResult {
    // 85 CJK chars = 255 bytes -> fits within 256-unit control_ranges cap.
    let cjk_255 = "汉".repeat(85);
    assert_eq!(cjk_255.len(), 255);
    let ok_255 = format!("前[[{cjk_255}]]后");
    let ranges = control_ranges(&ok_255)?;
    assert_eq!(ranges.len(), 1);
    assert_eq!(&ok_255[ranges[0].clone()], format!("[[{cjk_255}]]"));

    // 256 CJK chars accepted by `winnow::take_until(1..=256, "]]")` (which counts chars,
    // documented as BUG-2 vs 256-byte doc comment), while 257 CJK chars MUST be rejected
    // cleanly without panicking on UTF-8 boundaries!
    let cjk_257 = "汉".repeat(257);
    assert!(matches!(
        control_ranges(&format!("前[[{cjk_257}]]后")),
        Err(DirectorError::Invalid(_))
    ));

    // ASCII exact 256-byte vs 257-byte boundary.
    let ascii_256 = "x".repeat(256);
    assert_eq!(control_ranges(&format!("前[[{ascii_256}]]后"))?.len(), 1);
    let ascii_257 = "x".repeat(257);
    assert!(matches!(
        control_ranges(&format!("前[[{ascii_257}]]后")),
        Err(DirectorError::Invalid(_))
    ));
    Ok(())
}

#[test]
fn adv_director_extreme_speed_values_zero_neg_huge_nan_inf_subnormal() -> TestResult {
    for bad_speed in [
        "0", "-0.0", "-1", "-999", "0.2499", "4.0001", "100", "1e38", "1e-40", "NaN", "nan", "inf",
        "-inf", "infinity", "fast",
    ] {
        let script = format!("你好[[speed={bad_speed}]]世界");
        assert!(
            plan_utterances(&base_req(&script)?, 300).is_err(),
            "speed={bad_speed} must be rejected"
        );
    }
    Ok(())
}

#[test]
fn adv_director_extreme_pause_values_negative_float_overflow_and_suffixes() -> TestResult {
    for bad_pause in [
        "-1",
        "-5",
        "-500ms",
        "5001",
        "999999",
        "4294967296",
        "99999999999999999999",
        "100.5",
        "100s",
        "100MS",
        "ms",
        "NaN",
        "inf",
    ] {
        let script = format!("你好[[pause={bad_pause}]]世界");
        assert!(
            plan_utterances(&base_req(&script)?, 300).is_err(),
            "pause={bad_pause} must be rejected"
        );
    }

    // Valid exact boundaries with and without `ms`.
    let p0 = plan_utterances(&base_req("甲[[pause=0ms]]乙[[pause=5000ms]]丙")?, 300)?;
    assert_eq!(p0.utterances.len(), 3);
    assert_eq!(p0.utterances[1].pause_before_ms, 0);
    assert_eq!(p0.utterances[2].pause_before_ms, 5000);
    Ok(())
}

#[test]
fn adv_director_extreme_temp_values_zero_neg_nan_inf_out_of_range() -> TestResult {
    // Valid `Temperature` range is `0.05..=2.0`.
    for bad_temp in [
        "0", "-0.5", "0.049", "2.001", "100", "NaN", "inf", "-inf", "hot",
    ] {
        for key in ["temp", "temperature"] {
            let script = format!("你好[[{key}={bad_temp}]]世界");
            assert!(
                plan_utterances(&base_req(&script)?, 300).is_err(),
                "{key}={bad_temp} must be rejected"
            );
        }
    }
    Ok(())
}

#[test]
fn adv_director_unknown_emotion_names_and_case_sensitivity_matrix() -> TestResult {
    // Unknown emotion names must be rejected.
    for unknown in [
        "furious",
        "excited",
        "bored",
        "neutral_x",
        "开心极了",
        "123",
    ] {
        let script = format!("甲[[emo={unknown}:0.5]]乙");
        assert!(
            plan_utterances(&base_req(&script)?, 300).is_err(),
            "unknown emotion {unknown:?} must be rejected"
        );
    }

    // Case-insensitive emotion names and NONE reset work deterministically.
    let plan = plan_utterances(
        &base_req("甲[[emo=HAPPY:0.4,Calm:0.3]]乙[[emo=NONE]]丙[[emo=SAD]]丁")?,
        300,
    )?;
    assert_eq!(plan.utterances.len(), 4);
    let e1 = plan.utterances[1].request.emo_vector.ok_or("missing emo")?;
    assert!((e1.happy - 0.4).abs() < 1e-6);
    assert!((e1.calm - 0.3).abs() < 1e-6);
    assert!(plan.utterances[2].request.emo_vector.is_none());
    let e3 = plan.utterances[3]
        .request
        .emo_vector
        .ok_or("missing bare emo")?;
    assert!((e3.sad - 0.6).abs() < 1e-6, "bare emotion defaults to 0.6");
    Ok(())
}

#[test]
fn adv_director_emotion_weight_adversarial_nan_inf_negative_and_positional() -> TestResult {
    for bad_emo in [
        "calm:NaN",
        "calm:inf",
        "calm:-inf",
        "calm:-0.01",
        "calm:1.01",
        "calm:999",
        "calm:",
        ":0.5",
        ",,,",
        "0.1,0.2,0.3,0.4,0.5,0.6,0.7,1.5",
        "0.1,0.2,0.3,0.4,0.5,0.6,0.7,NaN",
    ] {
        let script = format!("甲[[emo={bad_emo}]]乙");
        assert!(
            plan_utterances(&base_req(&script)?, 300).is_err(),
            "invalid emo spec {bad_emo:?} must be rejected"
        );
    }

    // Valid 8-element positional vector succeeds.
    let pos = plan_utterances(&base_req("甲[[emo=0.1,0,0.2,0,0,0.3,0,0.4]]乙")?, 300)?;
    let emo = pos.utterances[1]
        .request
        .emo_vector
        .ok_or("expected positional emo")?;
    assert!((emo.happy - 0.1).abs() < 1e-6);
    assert!((emo.sad - 0.2).abs() < 1e-6);
    assert!((emo.melancholic - 0.3).abs() < 1e-6);
    assert!((emo.calm - 0.4).abs() < 1e-6);
    Ok(())
}

#[test]
fn adv_director_command_name_case_and_whitespace_strictness() -> TestResult {
    for bad in [
        "甲[[PAUSE=100]]乙",
        "甲[[Speed=1.0]]乙",
        "甲[[EMO=calm:0.3]]乙",
        "甲[[TEMP=0.8]]乙",
        "甲[[VOICE=tyr]]乙",
        "甲[[LANG=en]]乙",
        "甲[[RESET]]乙",
        "甲[[reset=true]]乙",
        "甲[[ pause=100 ]]乙",
        "甲[[pause = 100]]乙",
    ] {
        assert!(
            plan_utterances(&base_req(bad)?, 300).is_err(),
            "strict command syntax must reject {bad:?}"
        );
    }
    Ok(())
}

#[test]
fn adv_director_cjk_en_emoji_zwj_rtl_zero_character_loss_invariant() -> TestResult {
    let seg0 = "開篇🎙️繁體中文与English混合";
    let seg1 = "家庭👨‍👩‍👧‍👦\u{202E}反转\u{202C}<行|hang2>业测试";
    let seg2 = "尾声🚀零宽\u{200B}字符结束！";
    let script = format!(
        "{seg0}[[pause=250]][[emo=平静:0.4,低落:0.2]]{seg1}[[speed=1.1]][[temp=0.75]]{seg2}"
    );

    let plan = plan_utterances(&base_req(&script)?, 400)?;
    assert_eq!(plan.utterances.len(), 3);
    assert_eq!(plan.controls.len(), 4);

    let spoken: Vec<&str> = plan
        .utterances
        .iter()
        .map(|u| u.request.text.as_str())
        .collect();
    assert_eq!(spoken, vec![seg0, seg1, seg2]);

    // Every source range must slice back to the exact original UTF-8 text without byte drift.
    for (u, expected) in plan.utterances.iter().zip([seg0, seg1, seg2]) {
        assert_eq!(script.get(u.source.clone()), Some(expected));
    }
    Ok(())
}

#[test]
fn adv_director_cjk_punctuation_and_emoji_at_line_join_boundaries() -> TestResult {
    let script = "第一行🎙️\n第二行；\n第三行;\n第四行！\r\n第五行…\r\n第六行";
    let plan = plan_utterances(&base_req(script)?, 500)?;
    assert_eq!(plan.utterances.len(), 1);
    assert_eq!(
        plan.utterances[0].request.text.as_str(),
        "第一行🎙️， 第二行。 第三行。 第四行！ 第五行… 第六行"
    );
    Ok(())
}

#[test]
fn adv_director_utf8_source_ranges_cover_exact_slices_with_multibyte_controls() -> TestResult {
    let script = "🔥开始[[emo=愤怒:0.5,惊讶:0.2]]🌟中间[[pause=400]][[reset]]🎵结束";
    let plan = plan_utterances(&base_req(script)?, 300)?;
    assert_eq!(plan.controls.len(), 3);
    assert_eq!(plan.utterances.len(), 3);

    // Interleaved controls and utterance source ranges must cover the entire script strictly
    // in ascending order with zero overlap and valid UTF-8 slicing.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for u in &plan.utterances {
        let s = script
            .get(u.source.clone())
            .ok_or("invalid utf8 utterance range")?;
        assert!(!s.is_empty());
        spans.push((u.source.start, u.source.end));
    }
    for c in &plan.controls {
        let s = script.get(c.clone()).ok_or("invalid utf8 control range")?;
        assert!(s.starts_with("[[") && s.ends_with("]]"));
        spans.push((c.start, c.end));
    }
    spans.sort_unstable();
    assert_eq!(spans.first().map(|s| s.0), Some(0));
    assert_eq!(spans.last().map(|s| s.1), Some(script.len()));
    for w in spans.windows(2) {
        assert_eq!(w[0].1, w[1].0, "gap or overlap between spans {w:?}");
    }
    Ok(())
}

#[test]
fn adv_director_only_controls_and_whitespace_rejected() -> TestResult {
    for script in [
        "[[reset]]",
        "[[speed=1.0]][[emo=calm:0.3]]   \n\n\t[[reset]]",
        "[[voice=alice]][[lang=en]][[temp=0.7]]",
    ] {
        assert!(
            matches!(
                plan_utterances(&base_req(script)?, 300),
                Err(DirectorError::Invalid(_))
            ),
            "control-only script {script:?} must be rejected"
        );
    }
    Ok(())
}

#[test]
fn adv_director_trailing_pause_after_reset_or_multiple_pauses() -> TestResult {
    // Explicit non-zero trailing pause followed by [[reset]] with no spoken text must fail.
    assert!(matches!(
        plan_utterances(&base_req("你好。[[pause=300]][[reset]]")?, 300),
        Err(DirectorError::Invalid(_))
    ));

    // Trailing pause overwritten by [[pause=0]] is allowed.
    let ok = plan_utterances(&base_req("你好。[[pause=300]][[pause=0]]")?, 300)?;
    assert_eq!(ok.utterances.len(), 1);
    Ok(())
}

#[test]
fn adv_director_consecutive_pauses_last_wins_across_controls() -> TestResult {
    let script = "甲。[[pause=100]][[pause=500]][[speed=1.1]][[pause=250]]乙。";
    let plan = plan_utterances(&base_req(script)?, 600)?;
    assert_eq!(plan.utterances.len(), 2);
    assert_eq!(plan.utterances[1].pause_before_ms, 250);
    Ok(())
}

#[test]
fn adv_director_500_control_script_perf_determinism_and_128_utterance_cap() -> TestResult {
    // 1. 500-segment script: `control_ranges` parses all 500 tags deterministically and fast, while
    //    `plan_utterances` cleanly enforces the MAX_UTTERANCES = 128 DoS guard.
    let mut script_500 = String::new();
    for i in 0_usize..500 {
        if i > 0 {
            script_500.push_str("[[pause=100]]");
        }
        script_500.push_str(&format!("段{i}。"));
    }
    let t0 = Instant::now();
    let ranges_a = control_ranges(&script_500)?;
    let ranges_b = control_ranges(&script_500)?;
    let elapsed_500 = t0.elapsed();
    assert_eq!(ranges_a.len(), 499);
    assert_eq!(ranges_a, ranges_b, "control_ranges must be deterministic");
    assert!(
        elapsed_500.as_millis() < 500,
        "500-segment control_ranges took too long: {elapsed_500:?}"
    );
    assert!(matches!(
        plan_utterances(&base_req(&script_500)?, 300),
        Err(DirectorError::Invalid(_))
    ));

    // 2. 128-utterance script carrying 508 inline controls (~4 per utterance): fast &
    //    deterministic.
    let mut script_dense = String::new();
    for i in 0_usize..128 {
        if i > 0 {
            script_dense.push_str("[[pause=120]]");
        }
        script_dense.push_str("[[emo=calm:0.3]][[temp=0.75]][[speed=1.05]][[reset]]");
        script_dense.push_str(&format!("句{i}。"));
    }
    let t1 = Instant::now();
    let plan_a = plan_utterances(&base_req(&script_dense)?, 300)?;
    let plan_b = plan_utterances(&base_req(&script_dense)?, 300)?;
    let elapsed_dense = t1.elapsed();
    assert_eq!(plan_a.utterances.len(), 128);
    assert_eq!(plan_a.controls.len(), 128 * 4 + 127);
    assert_eq!(plan_a.controls, plan_b.controls);
    assert_eq!(
        plan_a
            .utterances
            .iter()
            .map(|u| (u.request.text.as_str(), u.pause_before_ms, u.source.clone()))
            .collect::<Vec<_>>(),
        plan_b
            .utterances
            .iter()
            .map(|u| (u.request.text.as_str(), u.pause_before_ms, u.source.clone()))
            .collect::<Vec<_>>()
    );
    assert!(
        elapsed_dense.as_millis() < 500,
        "dense 500+ control planning took too long: {elapsed_dense:?}"
    );
    Ok(())
}

#[test]
fn adv_director_128_paragraphs_cap_without_controls() -> TestResult {
    let ok_128 = (0_usize..128)
        .map(|i| format!("段落{i}"))
        .collect::<Vec<_>>()
        .join("\n\n");
    let plan = plan_utterances(&base_req(&ok_128)?, 200)?;
    assert_eq!(plan.utterances.len(), 128);
    assert_eq!(plan.utterances[0].pause_before_ms, 0);
    assert_eq!(plan.utterances[127].pause_before_ms, 200);

    let bad_129 = (0_usize..129)
        .map(|i| format!("段落{i}"))
        .collect::<Vec<_>>()
        .join("\n\n");
    assert!(matches!(
        plan_utterances(&base_req(&bad_129)?, 200),
        Err(DirectorError::Invalid(_))
    ));
    Ok(())
}

#[test]
fn adv_director_speed_clamping_with_extreme_base_duration_factor() -> TestResult {
    // Base duration_factor = 4.0 (slowest), inline speed = 0.25 -> raw 16.0 clamped to 4.0.
    let mut slow_base = base_req("甲[[speed=0.25]]乙")?;
    slow_base.cfm.duration_factor = DurationFactor::new(4.0)?;
    let plan_slow = plan_utterances(&slow_base, 300)?;
    assert!((plan_slow.utterances[1].request.cfm.duration_factor.get() - 4.0).abs() < 1e-6);

    // Base duration_factor = 0.25 (fastest), inline speed = 4.0 -> raw 0.0625 clamped to 0.25.
    let mut fast_base = base_req("甲[[speed=4.0]]乙")?;
    fast_base.cfm.duration_factor = DurationFactor::new(0.25)?;
    let plan_fast = plan_utterances(&fast_base, 300)?;
    assert!((plan_fast.utterances[1].request.cfm.duration_factor.get() - 0.25).abs() < 1e-6);
    Ok(())
}

#[test]
fn adv_director_reading_style_and_emotion_serde_roundtrip() -> TestResult {
    for (style, expected_json) in [
        (ReadingStyle::Natural, "\"natural\""),
        (ReadingStyle::Poetry, "\"poetry\""),
    ] {
        let json = serde_json::to_string(&style)?;
        assert_eq!(json, expected_json);
        let back: ReadingStyle = serde_json::from_str(&json)?;
        assert_eq!(back, style);
    }
    assert!(serde_json::from_str::<ReadingStyle>("\"dramatic\"").is_err());

    // EmotionVector JSON roundtrip matches compact control roundtrip.
    let emo = EmotionVector::new([0.1, 0.0, 0.2, 0.0, 0.0, 0.35, 0.0, 0.25])?;
    let serialized = serde_json::to_string(&emo)?;
    let back: EmotionVector = serde_json::from_str(&serialized)?;
    assert_eq!(emo, back);
    let reparsed = EmotionVector::parse_spec(&emo.format_compact())?.ok_or("expected emo")?;
    assert!((reparsed.melancholic - 0.35).abs() < 1e-3);
    assert!((reparsed.calm - 0.25).abs() < 1e-3);
    Ok(())
}

#[tokio::test]
async fn adv_director_config_yaml_adversarial_validation() -> TestResult {
    let dir = tempfile::tempdir()?;

    for (name, yaml) in [
        (
            "unknown_field.yaml",
            "model: deepseek-flash\nunknownField: 123\n",
        ),
        ("timeout_zero.yaml", "timeoutSecs: 0\n"),
        ("timeout_over.yaml", "timeoutSecs: 121\n"),
        ("tokens_low.yaml", "maxTokens: 255\n"),
        ("tokens_high.yaml", "maxTokens: 8193\n"),
        ("model_empty.yaml", "model: \"\"\n"),
        ("model_slash.yaml", "model: \"deepseek/bad\"\n"),
        ("model_space.yaml", "model: \"deepseek flash\"\n"),
    ] {
        let path = dir.path().join(name);
        fs::write(&path, yaml)?;
        assert!(
            DirectorConfig::from_yaml_file(&path).await.is_err(),
            "expected config rejection for {name}"
        );
    }

    // Over 64 KiB YAML file must be rejected cleanly.
    let huge_path = dir.path().join("huge.yaml");
    let huge = format!("# {}\nmodel: deepseek-flash\n", "x".repeat(66_000));
    fs::write(&huge_path, huge)?;
    assert!(matches!(
        DirectorConfig::from_yaml_file(&huge_path).await,
        Err(DirectorError::Invalid(_))
    ));

    // Valid exact boundary config accepted.
    let ok_path = dir.path().join("ok.yaml");
    fs::write(
        &ok_path,
        "model: deepseek-v4.1_flash\ntimeoutSecs: 120\nmaxTokens: 8192\n",
    )?;
    let cfg = DirectorConfig::from_yaml_file(&ok_path).await?;
    assert_eq!(cfg.model, "deepseek-v4.1_flash");
    assert_eq!(cfg.timeout_secs, 120);
    assert_eq!(cfg.max_tokens, 8192);
    Ok(())
}

#[test]
fn adv_director_api_key_adversarial_rejection_and_debug_redaction() -> TestResult {
    let oversized_key = "k".repeat(513);
    for bad_key in [
        "",
        " ",
        "sk test",
        "sk\ntest",
        "sk\ttest",
        "sk\0test",
        oversized_key.as_str(),
    ] {
        assert!(
            matches!(
                Director::new(
                    DirectorConfig::default(),
                    SecretString::from(bad_key.to_owned())
                ),
                Err(DirectorError::MissingKey)
            ),
            "bad key len={} must fail with MissingKey",
            bad_key.len()
        );
    }

    let exact_512 = "S".repeat(512);
    let dir = Director::new(
        DirectorConfig::default(),
        SecretString::from(exact_512.clone()),
    )?;
    let dbg = format!("{dir:?}");
    assert!(
        !dbg.contains(&exact_512),
        "Debug output must redact API key"
    );
    Ok(())
}

#[tokio::test]
async fn adv_director_direct_units_offline_adversarial_limits() -> TestResult {
    let director = Director::new(
        DirectorConfig::default(),
        SecretString::from("sk-offline-test"),
    )?;

    // 0 units
    assert!(matches!(
        director
            .direct_units(&[], ReadingStyle::Natural, None)
            .await,
        Err(DirectorError::Invalid(_))
    ));
    // 129 units
    let many = vec!["hello"; 129];
    assert!(matches!(
        director
            .direct_units(&many, ReadingStyle::Natural, None)
            .await,
        Err(DirectorError::Invalid(_))
    ));
    // Whitespace-only, `[[` control injection, NUL byte
    for bad in ["   ", "text [[pause=100]]", "bad\0unit"] {
        assert!(matches!(
            director
                .direct_units(&[bad], ReadingStyle::Natural, None)
                .await,
            Err(DirectorError::Invalid(_))
        ));
    }
    // Total > 16,384 bytes
    let huge = "a".repeat(16_385);
    assert!(matches!(
        director
            .direct_units(&[huge.as_str()], ReadingStyle::Natural, None)
            .await,
        Err(DirectorError::Invalid(_))
    ));
    // Brief > 1,024 bytes or with NUL
    let long_brief = "b".repeat(1_025);
    assert!(matches!(
        director
            .direct_units(&["ok"], ReadingStyle::Poetry, Some(long_brief.as_str()))
            .await,
        Err(DirectorError::Invalid(_))
    ));
    assert!(matches!(
        director
            .direct_units(&["ok"], ReadingStyle::Poetry, Some("bad\0brief"))
            .await,
        Err(DirectorError::Invalid(_))
    ));
    Ok(())
}

#[tokio::test]
async fn adv_director_annotate_offline_adversarial_limits() -> TestResult {
    let director = Director::new(
        DirectorConfig::default(),
        SecretString::from("sk-offline-test"),
    )?;

    let huge = "a".repeat(16_385);
    let too_many_stanzas = "line\n\n".repeat(129);
    let too_many_couplets = "一句。\n".repeat(129);

    for (input, poetry) in [
        ("", false),
        ("   \n\n\t ", false),
        ("hello [[speed=1.0]] world", false),
        ("hello\0world", false),
        (huge.as_str(), false),
        (too_many_stanzas.as_str(), false),
        (too_many_couplets.as_str(), true),
    ] {
        assert!(
            matches!(
                director.annotate(input, poetry).await,
                Err(DirectorError::Invalid(_))
            ),
            "expected offline rejection for annotate(len={}, poetry={poetry})",
            input.len()
        );
    }
    Ok(())
}

#[test]
fn adv_director_prepend_silence_adversarial_bounds_and_bit_preservation() -> TestResult {
    // Duration 0 is an exact no-op.
    let mut pcm = vec![12_i16, -34, 567, i16::MAX, i16::MIN];
    let orig = pcm.clone();
    prepend_silence(&mut pcm, 22_050, 0)?;
    assert_eq!(pcm, orig);

    // Exact max duration 5000 ms at 48,000 Hz = 240,000 zeros prepended.
    prepend_silence(&mut pcm, 48_000, 5_000)?;
    assert_eq!(pcm.len(), 240_000 + orig.len());
    assert!(pcm[..240_000].iter().all(|&s| s == 0));
    assert_eq!(&pcm[240_000..], orig.as_slice());

    // Invalid durations & sample rates rejected without mutating PCM.
    let mut untouched = vec![99_i16; 4];
    for (sr, ms) in [
        (0_u32, 100_u32),
        (7_999, 100),
        (48_001, 100),
        (22_050, 5_001),
        (48_000, u32::MAX),
    ] {
        assert!(matches!(
            prepend_silence(&mut untouched, sr, ms),
            Err(DirectorError::Invalid(_))
        ));
    }
    assert_eq!(untouched, vec![99_i16; 4]);
    Ok(())
}
