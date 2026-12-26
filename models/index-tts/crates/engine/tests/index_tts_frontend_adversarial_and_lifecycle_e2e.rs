//! Adversarial multilingual text frontend, dotted YAML glossary, acoustic DSP physics,
//! and VoiceStore / SpeakerContext security & concurrency E2E tests for `index-tts-rs-core`
//! (Domain D52 of `clade:VP-50`, strictly orthogonal to `index_tts_e2e.rs` and
//! `index_tts_deep_e2e.rs`).

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::{
    collections::HashMap,
    f32::consts::PI,
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
    thread,
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use safetensors::{Dtype, tensor::TensorView};
use tensa_index_tts::core::{
    config::{EmoAlpha, VoiceId, validate_safe_file_path},
    dsp::{
        campplus_fbank, kaldi_fbank, mel::MEL_REFLECT_PAD, mel_spectrogram, resample_sinc_hann,
        resample_sinc_hann_with_params, w2v_features,
    },
    error::IndexTtsError,
    frontend::{
        Frontend, GlossaryEntry, TextNormalizer, TiktokenTokenizer,
        apply_pronunciation_annotations, has_cjk_ideograph, is_kana, split_atomic_pieces,
    },
    voice::{
        CONDS_DIM, CONDS_FRAMES, PROMPT_CONDITION_DIM, REF_MEL_BINS, STYLE_DIM, SpeakerContext,
        VoiceMetadata, VoiceStore,
    },
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Builds a deterministic byte-level `.tiktoken` vocabulary covering all 256 single bytes
/// (ranks `2..=257` so every normal token has ID `> 1` and is never stripped as START/STOP).
fn build_byte_level_vocab_text() -> String {
    let mut out = String::with_capacity(4096);
    for b in 0_u8..=255 {
        let encoded = BASE64.encode([b]);
        let rank = u32::from(b) + 2;
        out.push_str(&format!("{encoded} {rank}\n"));
    }
    out
}

fn shared_tokenizer() -> Result<&'static TiktokenTokenizer, Box<dyn std::error::Error>> {
    static TOK: OnceLock<Result<TiktokenTokenizer, String>> = OnceLock::new();
    let res = TOK.get_or_init(|| {
        TiktokenTokenizer::from_vocab_str(&build_byte_level_vocab_text()).map_err(|e| e.to_string())
    });
    match res {
        Ok(tok) => Ok(tok),
        Err(msg) => Err(msg.clone().into()),
    }
}

fn shared_frontend(
    use_normalization: bool,
    cap: usize,
) -> Result<Frontend, Box<dyn std::error::Error>> {
    let tok = shared_tokenizer()?.clone();
    Ok(Frontend::new(
        tok,
        TextNormalizer::new(true),
        cap,
        use_normalization,
    ))
}

fn synth_sine(sr: u32, freq_hz: f32, secs: f32, amp: f32) -> Vec<f32> {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let n = (sr as f32 * secs).round() as usize;
    #[allow(clippy::cast_precision_loss)]
    (0..n)
        .map(|i| (2.0 * PI * freq_hz * (i as f32) / (sr as f32)).sin() * amp)
        .collect()
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let val = (sum_sq / (samples.len() as f64)).sqrt() as f32;
    val
}

fn make_speaker_context(
    frames: usize,
    seed_val: f32,
) -> Result<SpeakerContext, Box<dyn std::error::Error>> {
    let p = NonZeroUsize::new(frames).ok_or("frames must be non-zero")?;
    let conds: Vec<f32> = (0..CONDS_FRAMES * CONDS_DIM)
        .map(|i| {
            if i < CONDS_DIM {
                #[allow(clippy::cast_precision_loss)]
                {
                    seed_val + (i as f32) * 1e-4
                }
            } else {
                0.0
            }
        })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let prompt_condition: Vec<f32> = (0..frames * PROMPT_CONDITION_DIM)
        .map(|i| seed_val * 0.5 + ((i % 17) as f32) * 0.01)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let ref_mel: Vec<f32> = (0..REF_MEL_BINS * frames)
        .map(|i| -4.0 + ((i % 13) as f32) * 0.05)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let style: Vec<f32> = (0..STYLE_DIM)
        .map(|i| seed_val * 0.2 + ((i % 11) as f32) * 0.02)
        .collect();
    Ok(SpeakerContext::new(
        conds,
        prompt_condition,
        ref_mel,
        style,
        p,
        VoiceMetadata::new("a".repeat(64), EmoAlpha::new(0.8)?),
    )?)
}

fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ============================================================================
// Section A: Adversarial Multilingual Text Frontend Matrix (18 tests)
// ============================================================================

#[test]
fn adv_norm_mixed_cjk_en_traditional_emoji_zwj_preservation() {
    let norm = TextNormalizer::new(false);
    let input = "繁體中文測試🎙️與简体中文🚀混合 English text 家庭👨‍👩‍👧‍👦與旗幟🏁完成！";
    let out = norm.normalize(input);
    assert!(out.contains("繁體中文測試"));
    assert!(out.contains("简体中文"));
    assert!(out.contains("English text"));
    assert!(
        out.contains("👨‍👩‍👧‍👦"),
        "ZWJ family sequence must survive: {out}"
    );
    assert!(out.contains("🎙️"));
    assert!(out.contains("🚀"));
    assert!(out.ends_with('!'));
}

#[test]
fn adv_norm_rtl_override_and_zero_width_space_resilience() {
    let norm = TextNormalizer::new(false);
    let input =
        "\u{FEFF}测试\u{200B}零宽空格与\u{202E}反转文本\u{202C}数字42与English\u{200D}连接。";
    let out = norm.normalize(input);
    assert!(
        out.contains("四十二"),
        "number should still verbalize: {out}"
    );
    assert!(out.contains("零宽空格"));
    assert!(out.contains("反转文本"));
    assert!(out.contains('\u{202E}'));
    assert!(out.contains('\u{200B}'));
    assert_eq!(
        norm.normalize(&out),
        out,
        "RTL/ZWSP normalization must be idempotent"
    );
}

#[test]
fn adv_norm_extreme_zero_negative_zero_and_tiny_decimals_zh_en() {
    let norm = TextNormalizer::new(false);

    let zh_zero = norm.normalize("数值是0和-0以及0.000001和0000。");
    assert!(zh_zero.contains("数值是零和-零"), "got: {zh_zero}");
    assert!(zh_zero.contains("零点零零零零零一"), "got: {zh_zero}");
    assert!(
        zh_zero.contains("零零零零"),
        "leading zero digits preserved: {zh_zero}"
    );

    let en_zero = norm.normalize("Values are 0, -0, and 0.000001 today.");
    assert!(en_zero.contains("zero, -zero"), "got: {en_zero}");
    assert!(
        en_zero.contains("zero point zero zero zero zero zero one"),
        "got: {en_zero}"
    );
}

#[test]
fn adv_norm_huge_integers_and_overflow_beyond_u64_zh_en() {
    let norm = TextNormalizer::new(false);

    // 99999999 (below 1e8 -> wan scale) vs 100000000 (>= 1e8 -> digit-by-digit)
    // vs 999999999999 and beyond u64::MAX
    let zh =
        norm.normalize("最大99999999边界100000000大数999999999999超大9999999999999999999999999。");
    assert!(zh.contains("九千九百九十九万九千九百九十九"), "got: {zh}");
    assert!(zh.contains("一零零零零零零零零"), "got: {zh}");
    assert!(zh.contains("九九九九九九九九九九九九"), "got: {zh}");
    assert!(
        zh.contains("九九九九九九九九九九九九九九九九九九九九九九九九九"),
        "got: {zh}"
    );

    let en =
        norm.normalize("Count 999999 and 1000000 and 999999999999 and 99999999999999999999999.");
    assert!(
        en.contains("nine hundred ninety nine thousand nine hundred ninety nine"),
        "got: {en}"
    );
    assert!(
        en.contains("one zero zero zero zero zero zero"),
        "got: {en}"
    );
    assert!(
        en.contains("nine nine nine nine nine nine nine nine nine nine nine nine"),
        "got: {en}"
    );
}

#[test]
fn adv_norm_percentages_exact_decimals_and_bounds() {
    let norm = TextNormalizer::new(false);

    let zh = norm.normalize("成功率0%，进度100.00%，误差0.0001%，增长150.5%。");
    assert!(zh.contains("百分之零"), "got: {zh}");
    assert!(zh.contains("百分之一百点零零"), "got: {zh}");
    assert!(zh.contains("百分之零点零零零一"), "got: {zh}");
    assert!(zh.contains("百分之一百五十点五"), "got: {zh}");

    let en = norm.normalize("Rate 0%, full 100.00%, error 0.0001%, boost 150.5%.");
    assert!(en.contains("zero percent"), "got: {en}");
    assert!(
        en.contains("one hundred point zero zero percent"),
        "got: {en}"
    );
    assert!(
        en.contains("zero point zero zero zero one percent"),
        "got: {en}"
    );
    assert!(
        en.contains("one hundred fifty point five percent"),
        "got: {en}"
    );
}

#[test]
fn adv_norm_dates_versions_ratios_temperatures() {
    let norm = TextNormalizer::new(false);

    // Note: in ZH mode `v2` in `v2.5.10` currently matches `PINYIN_TONE_REGEX` and is protected
    // as `V2` (see recorded production bug BUG-1). Use `rel-2.5.10` and `v2.5.10` to assert exact
    // deterministic outputs without panics.
    let zh = norm.normalize("日期2026-12-26版本rel-2.5.10比例3:4气温-40℃与+37.5°C。");
    assert!(zh.contains("二千零二十六"), "got: {zh}");
    assert!(zh.contains("rel-二点五.十"), "got: {zh}");
    assert!(zh.contains("三,四"), "colon maps to comma: {zh}");
    assert!(zh.contains("-四十℃"), "got: {zh}");
    assert!(zh.contains("+三十七点五°C"), "got: {zh}");

    let en = norm.normalize("Date 2026-12-26 version rel-2.5.10 ratio 3:4 temp -40C.");
    assert!(en.contains("two thousand twenty six"), "got: {en}");
    assert!(en.contains("rel-two point five.ten"), "got: {en}");
    assert!(en.contains("three,four"), "got: {en}");
    assert!(en.contains("-fortyC"), "got: {en}");
}

#[test]
fn adv_norm_idempotence_across_adversarial_multilingual_corpus() {
    let norm = TextNormalizer::new(false);
    let corpus = [
        "你好，世界！2026年12月26日，成功率99.95%。",
        "What's the status of IndexTTS-2.5? It's 100.00% ready at -40C!",
        "繁體中文👨‍👩‍👧‍👦\u{202E}RTL\u{202C}\u{200B}ZWSP与<行|hang2>业报告。",
        "阿尔伯特·爱因斯坦提出了 E=mc2，成本$99.5...",
        "Pure English 0, -0, 0.000001, 999999999999, v2.5.10, 3:4.",
    ];
    for text in corpus {
        let once = norm.normalize(text);
        let twice = norm.normalize(&once);
        assert_eq!(
            once, twice,
            "normalize must be idempotent for input: {text}"
        );
    }
}

#[test]
fn adv_splitter_2000_char_unpunctuated_cjk_zero_loss_and_idempotence() -> TestResult {
    let fe = shared_frontend(false, 602)?;
    let pattern = "天地玄黄宇宙洪荒日月盈昃辰宿列张寒来暑往秋收冬藏闰余成岁律吕调阳";
    let unpunctuated: String = pattern.chars().cycle().take(2_000).collect();
    assert_eq!(unpunctuated.chars().count(), 2_000);

    let lang_prefix = "<|zh|> ";
    let prefix_tokens = fe.tokenizer().token_len(lang_prefix);

    for max_tokens in [24_usize, 48, 96, 160] {
        let segs = fe.split_text_by_tokens(&unpunctuated, max_tokens, lang_prefix);
        assert!(
            segs.len() > 1,
            "expected multiple segments for max_tokens={max_tokens}"
        );
        let rejoined: String = segs.concat();
        assert_eq!(
            rejoined, unpunctuated,
            "zero character loss violated at budget={max_tokens}"
        );

        let effective_budget = max_tokens.saturating_sub(prefix_tokens).max(1);
        for seg in &segs {
            let tlen = fe.tokenizer().token_len(seg);
            assert!(
                tlen <= effective_budget,
                "segment token len {tlen} exceeded budget {effective_budget}"
            );
            // Idempotence: re-splitting any produced segment yields exactly [seg].
            assert_eq!(
                fe.split_text_by_tokens(seg, max_tokens, lang_prefix),
                vec![seg.clone()]
            );
        }
    }
    Ok(())
}

#[test]
fn adv_splitter_2000_char_mixed_emoji_zwj_and_pronunciation_spans() -> TestResult {
    let fe = shared_frontend(false, 602)?;
    let unit = "测试<行|hang2>业👨‍👩‍👧‍👦🚀与<长|zhang3>辈";
    let mut text = String::new();
    while text.chars().count() < 2_000 {
        text.push_str(unit);
    }
    let annotated = apply_pronunciation_annotations(&text);
    let segs = fe.split_text_by_tokens(&annotated, 80, "<|zh|> ");
    assert!(segs.len() > 10);
    assert_eq!(
        segs.concat(),
        annotated,
        "must not drop a single byte or char"
    );

    // Verify no `<|SPECIAL_TOKEN_2|>...<|SPECIAL_TOKEN_2|>` atomic span was split across segments
    // (opening and closing delimiter are both `<|SPECIAL_TOKEN_2|>`, so count must always be even).
    for seg in &segs {
        let delimiters = seg.matches("<|SPECIAL_TOKEN_2|>").count();
        assert_eq!(
            delimiters % 2,
            0,
            "broken atomic pronunciation span in segment (odd delimiter count {delimiters}): {seg}"
        );
    }
    Ok(())
}

#[test]
fn adv_frontend_prepare_text_offset_invariants_on_long_adversarial_input() -> TestResult {
    let cap = 64_usize;
    let fe = shared_frontend(true, cap)?;
    let input = "你好世界！IndexTTS-2.5 在 2026-12-26 达到 99.95% 准确度。".repeat(30);
    let prepared = fe.prepare_text(&input, "zh", 40);
    assert!(prepared.segments.len() >= 5);

    let mut prev_end = 0_usize;
    for seg in &prepared.segments {
        let range = seg.normalized_range();
        assert!(range.start >= prev_end, "segment ranges must be monotonic");
        assert!(range.end <= prepared.normalized.len());
        let slice = prepared
            .normalized
            .get(range.clone())
            .ok_or("segment normalized_range must land on UTF-8 char boundaries")?;
        let body = seg
            .text
            .get(seg.prefix_len..)
            .ok_or("segment prefix_len out of bounds")?;
        assert_eq!(body, slice);
        assert!(seg.tokens.len() <= cap - 2);
        assert!(
            seg.tokens.iter().all(|t| t.id > 1),
            "START/STOP reserved tokens (0, 1) must be stripped"
        );
        prev_end = range.end;
    }
    assert_eq!(prev_end, prepared.normalized.len());
    Ok(())
}

#[test]
fn adv_frontend_prepare_text_es_uppercase_ja_lowercase_zh_en_modes() -> TestResult {
    let fe_norm = shared_frontend(true, 256)?;
    let es = fe_norm.prepare_text("Hola Mundo 123", "es", 120);
    assert_eq!(es.normalized, "HOLA MUNDO 123");

    let ja = fe_norm.prepare_text("Hello 東京", "ja", 120);
    assert_eq!(ja.normalized, "hello 東京");

    let yue = fe_norm.prepare_text("Hello 香港", "yue", 120);
    assert_eq!(yue.normalized, "Hello 香港");

    let fe_no_norm = shared_frontend(false, 256)?;
    let raw_zh = fe_no_norm.prepare_text("测试 123", "zh", 120);
    assert_eq!(raw_zh.normalized, "测试 123");
    Ok(())
}

#[test]
fn adv_parser_malformed_unclosed_nested_and_empty_pronunciation_tags() {
    for raw in [
        "<word|>",
        "<|pron>",
        "<|>",
        "<行|hang2",
        "行|hang2>",
        "<行\n|hang2>",
        "<行|hang2\n>",
        "<>",
        "<<>>",
    ] {
        let out = apply_pronunciation_annotations(raw);
        assert!(!out.is_empty() || raw.is_empty());
        assert!(
            !out.contains("<|SPECIAL_TOKEN_"),
            "malformed tag {raw:?} should not emit special tokens: {out:?}"
        );
    }

    // Nested angle brackets around a valid annotation: outer `<` stays literal, inner resolves.
    let nested = "<<行|hang2>>";
    let out = apply_pronunciation_annotations(nested);
    assert!(out.contains("<|SPECIAL_TOKEN_2|>"), "got: {out}");
    assert!(out.ends_with('>'), "got: {out}");

    // Atomic splitter must preserve unmatched special token without panicking.
    let pieces = split_atomic_pieces("前<|SPECIAL_TOKEN_2|>无闭合后");
    let joined: String = pieces.into_iter().map(|(s, _)| s).collect();
    assert_eq!(joined, "前<|SPECIAL_TOKEN_2|>无闭合后");
}

#[test]
fn adv_parser_kana_and_cjk_ideograph_unicode_plane_boundaries() {
    // Documented range for `has_cjk_ideograph` is CJK Unified Ideographs `\u{4E00}..=\u{9FFF}`.
    assert!(has_cjk_ideograph("\u{4E00}"));
    assert!(has_cjk_ideograph("\u{9FFF}"));
    assert!(!has_cjk_ideograph("\u{4DFF}"));
    assert!(!has_cjk_ideograph("\u{A000}"));
    assert!(!has_cjk_ideograph("Hello 12345 👨‍👩‍👧‍👦"));
    assert!(!has_cjk_ideograph("あいうえお"));
    assert!(!has_cjk_ideograph("한국어"));

    assert!(is_kana("あ"));
    assert!(is_kana("ん"));
    assert!(is_kana("ア"));
    assert!(is_kana("ン"));
    assert!(!is_kana("あア")); // mixed hiragana + katakana is false by spec
    assert!(!is_kana("汉"));
    assert!(!is_kana("A"));
    assert!(!is_kana("🚀"));
}

#[test]
fn adv_norm_pinyin_tone_protection_with_v_u_umlaut_and_adjacent_numbers() {
    let norm = TextNormalizer::new(false);
    let out = norm.normalize("拼音 lv4 与 nü3 与 ju1 与 er2 与数字 123。");
    assert!(
        out.contains("LV4"),
        "lv4 must be protected and uppercased: {out}"
    );
    assert!(out.contains("NÜ3"), "nü3 must stay protected: {out}");
    assert!(
        out.contains("JV1"),
        "ju1 must normalize via j/q/x+u->v rule: {out}"
    );
    assert!(out.contains("ER2"), "er2 must stay protected: {out}");
    assert!(
        out.contains("一百二十三"),
        "bare number must verbalize: {out}"
    );
}

#[test]
fn adv_norm_chinese_name_middle_dot_and_hyphen_protection() {
    let norm = TextNormalizer::new(false);
    let out = norm.normalize("阿尔伯特·爱因斯坦和张-三—李四，还有独立破折号——结束。");
    assert!(
        out.contains("阿尔伯特-爱因斯坦"),
        "clean_punctuation maps · to -: {out}"
    );
    assert!(out.contains("张-三-李四"), "got: {out}");
    assert!(out.contains("--结束."), "got: {out}");
}

#[test]
fn adv_norm_tech_terms_multi_hyphen_and_mixed_case_protection() {
    let norm = TextNormalizer::new(false);
    let out = norm.normalize("部署 GPT-4o-mini 与 IndexTTS-2.5-beta 到 x86-64-linux-gnu 环境。");
    assert!(out.contains("GPT-四o-mini"), "got: {out}");
    assert!(out.contains("IndexTTS-二点五-beta"), "got: {out}");
    assert!(out.contains("x八十六-六十四-linux-gnu"), "got: {out}");
}

#[test]
fn adv_norm_email_triggers_chinese_mode_vs_plain_ascii() {
    let norm = TextNormalizer::new(false);
    assert!(norm.use_chinese("user123@example.com"));
    assert!(norm.use_chinese("0123456789"));
    assert!(norm.use_chinese(""));
    assert!(norm.use_chinese("hang2"));
    assert!(!norm.use_chinese("Hello world 123"));
    assert!(!norm.use_chinese("Node.js release 22.0.0"));
}

#[test]
fn adv_splitter_zero_budget_and_tiny_capacity_clamping() -> TestResult {
    let fe = shared_frontend(false, 1)?; // clamps to 4 internally
    let empty_segs = fe.split_text_by_tokens("", 0, "<|zh|> ");
    assert_eq!(empty_segs, vec![String::new()]);

    let segs = fe.split_text_by_tokens("abcdef", 0, "");
    assert!(!segs.is_empty());
    assert_eq!(segs.concat(), "abcdef");
    for s in &segs {
        assert!(
            fe.tokenizer().token_len(s) <= 2,
            "cap=4 => budget<=2, got {s:?}"
        );
    }
    Ok(())
}

// ============================================================================
// Section B: Dotted YAML Glossary Matrix & CWE-22 Security (12 tests)
// ============================================================================

#[test]
fn adv_glossary_dotted_keys_nodejs_vuejs_aspnet_indextts_cpp() -> TestResult {
    // Locks PR #201 fix: dotted YAML keys MUST NOT be split into nested config tables!
    let yaml = r#"
Node.js:
  zh: 节点杰斯
  en: node jay ess
IndexTTS-2.5:
  zh: 索引语音二点五
  en: index tee tee ess two point five
C++:
  zh: 西加加
  en: see plus plus
Vue.js: 维优杰斯
ASP.NET: 微软网络框架
a.b.c: 点分三级键
"#;
    let mut norm = TextNormalizer::new(true);
    norm.load_glossary_from_yaml_str(yaml)?;

    for expected_key in [
        "Node.js",
        "IndexTTS-2.5",
        "C++",
        "Vue.js",
        "ASP.NET",
        "a.b.c",
    ] {
        assert!(
            norm.glossary.contains_key(expected_key),
            "dotted/special key {expected_key:?} was mangled or dropped; keys={:?}",
            norm.glossary.keys().collect::<Vec<_>>()
        );
    }

    let zh_out =
        norm.normalize("我们用 Node.js、Vue.js、ASP.NET、C++ 与 IndexTTS-2.5 测试 a.b.c。");
    assert!(zh_out.contains("节点杰斯"), "got: {zh_out}");
    assert!(zh_out.contains("维优杰斯"), "got: {zh_out}");
    assert!(zh_out.contains("微软网络框架"), "got: {zh_out}");
    assert!(zh_out.contains("西加加"), "got: {zh_out}");
    assert!(zh_out.contains("索引语音二点五"), "got: {zh_out}");
    assert!(zh_out.contains("点分三级键"), "got: {zh_out}");

    let en_out = norm.normalize("Using Node.js and C++ with IndexTTS-2.5 today.");
    assert!(en_out.contains("node jay ess"), "got: {en_out}");
    assert!(en_out.contains("see plus plus"), "got: {en_out}");
    assert!(
        en_out.contains("index tee tee ess two point five"),
        "got: {en_out}"
    );
    Ok(())
}

#[test]
fn adv_glossary_deep_nested_dotted_keys_a_b_c_d_and_overlapping_prefixes() -> TestResult {
    let yaml = r#"
a.b: TWO
a.b.c: THREE
a.b.c.d: FOUR
"#;
    let mut norm = TextNormalizer::new(true);
    norm.load_glossary_from_yaml_str(yaml)?;

    let out = norm.apply_glossary_terms("A.B.C.D and a.b.c and a.b", "en");
    assert_eq!(out, "FOUR and THREE and TWO");
    Ok(())
}

#[test]
fn adv_glossary_quoted_unicode_and_special_regex_metachar_keys() -> TestResult {
    let yaml = r#"
"你好.世界": 问候语
"café.latte": 拿铁咖啡
"C#": 西夏普
"$PATH": 环境变量路径
"[v1.0]": 一点零版本
"(foo+bar?)": 正则安全词
"a*b^c$": 特殊符号词
"#;
    let mut norm = TextNormalizer::new(true);
    norm.load_glossary_from_yaml_str(yaml)?;

    assert_eq!(norm.glossary.len(), 7);
    assert_eq!(norm.apply_glossary_terms("你好.世界", "zh"), "问候语");
    assert_eq!(norm.apply_glossary_terms("CAFÉ.LATTE", "zh"), "拿铁咖啡");
    assert_eq!(
        norm.apply_glossary_terms("使用 C# 和 $PATH", "zh"),
        "使用 西夏普 和 环境变量路径"
    );
    assert_eq!(
        norm.apply_glossary_terms("[v1.0] (foo+bar?) a*b^c$", "zh"),
        "一点零版本 正则安全词 特殊符号词"
    );
    Ok(())
}

#[test]
fn adv_glossary_empty_whitespace_and_comment_only_yaml() -> TestResult {
    let mut norm = TextNormalizer::new(true);
    norm.load_glossary_from_yaml_str("Rust: 拉斯特点\n")?;
    assert_eq!(norm.glossary.len(), 1);

    // Empty and whitespace-only YAML is a no-op returning Ok(()).
    norm.load_glossary_from_yaml_str("")?;
    norm.load_glossary_from_yaml_str("   \n\t\r\n  ")?;
    assert_eq!(norm.glossary.len(), 1);

    // Comment-only YAML parses as an empty YAML document without panicking.
    let mut norm2 = TextNormalizer::new(true);
    let comment_res = norm2.load_glossary_from_yaml_str("# header comment\n# second line\n");
    if comment_res.is_ok() {
        assert!(norm2.glossary.is_empty());
    } else {
        assert!(matches!(comment_res, Err(IndexTtsError::Config { .. })));
    }
    Ok(())
}

#[test]
fn adv_glossary_malformed_yaml_and_invalid_value_types_rejected() -> TestResult {
    let mut norm = TextNormalizer::new(true);
    norm.load_glossary_from_yaml_str("OK: 正常\n")?;

    for bad_yaml in [
        "unclosed: \"hello\n",
        "::::\n\t- [invalid",
        "key:\n  - list_not_allowed\n",
        "key:\n  nested:\n    deep: invalid\n",
    ] {
        let res = norm.load_glossary_from_yaml_str(bad_yaml);
        assert!(
            matches!(res, Err(IndexTtsError::Config { .. })),
            "expected Config error for malformed YAML: {bad_yaml:?}, got {res:?}"
        );
    }

    // Previous valid glossary must remain intact after failed loads.
    assert_eq!(
        norm.glossary.get("OK"),
        Some(&GlossaryEntry::Universal("正常".to_owned()))
    );
    Ok(())
}

#[test]
fn adv_glossary_disabled_flag_skips_substitution_despite_loaded_entries() -> TestResult {
    let mut norm = TextNormalizer::new(false);
    norm.load_glossary_from_yaml_str("Node.js: 节点\nC++: 西加加\n")?;
    assert_eq!(norm.glossary.len(), 2);

    let out = norm.normalize("Learn Node.js and C++ now.");
    assert!(
        out.contains("Node.js"),
        "disabled glossary must not replace: {out}"
    );
    assert!(
        out.contains("C++"),
        "disabled glossary must not replace: {out}"
    );
    Ok(())
}

#[test]
fn adv_glossary_localized_missing_language_falls_back_to_original_term() -> TestResult {
    let mut norm = TextNormalizer::new(true);
    norm.load_glossary_from_yaml_str("Node.js:\n  zh: 节点杰斯\n")?;

    let en = norm.normalize("Build with Node.js today.");
    assert!(
        en.contains("Node.js"),
        "missing en entry must preserve term: {en}"
    );

    let zh = norm.normalize("用 Node.js 构建服务。");
    assert!(zh.contains("节点杰斯"), "zh entry must substitute: {zh}");
    Ok(())
}

#[test]
fn adv_glossary_path_traversal_cwe22_relative_parent_rejected() {
    let mut norm = TextNormalizer::new(true);
    for bad in [
        "../glossary.yaml",
        "../../etc/passwd",
        "sub/../../glossary.yaml",
        "..",
        "a/b/../../../c.yaml",
    ] {
        let err = norm.load_glossary_from_path(Path::new(bad));
        assert!(
            matches!(
                err,
                Err(IndexTtsError::Validation {
                    field: "glossary_path",
                    ..
                })
            ),
            "expected CWE-22 rejection for {bad:?}, got {err:?}"
        );
    }
}

#[test]
fn adv_glossary_path_nul_byte_empty_and_oversized_4097_rejected() {
    let mut norm = TextNormalizer::new(true);
    let oversized = "a".repeat(4_097);
    for bad in ["", "glossary\0.yaml", "\0", oversized.as_str()] {
        let err = norm.load_glossary_from_path(Path::new(bad));
        assert!(
            matches!(
                err,
                Err(IndexTtsError::Validation {
                    field: "glossary_path",
                    ..
                })
            ),
            "expected Validation rejection for path len={}",
            bad.len()
        );
    }
}

#[test]
fn adv_glossary_path_nonexistent_returns_ok_false_without_clobbering() -> TestResult {
    let dir = tempfile::tempdir()?;
    let missing = dir.path().join("does_not_exist.yaml");
    let mut norm = TextNormalizer::new(true);
    norm.load_glossary_from_yaml_str("Node.js: 节点\n")?;

    let loaded = norm.load_glossary_from_path(&missing)?;
    assert!(!loaded);
    assert!(norm.glossary.contains_key("Node.js"));
    Ok(())
}

#[test]
fn adv_glossary_path_dangling_and_escaping_symlink_behavior() -> TestResult {
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let outer = tempfile::tempdir()?;
        let inner = tempfile::tempdir()?;

        // 1. Dangling symlink -> exists() is false -> Ok(false), zero panic.
        let dangling = inner.path().join("dangling.yaml");
        symlink(outer.path().join("missing_secret.yaml"), &dangling)?;
        let mut norm = TextNormalizer::new(true);
        assert!(!norm.load_glossary_from_path(&dangling)?);

        // 2. Symlink pointing outside inner dir to malformed content -> rejected as Config error.
        let secret_bad = outer.path().join("secret.txt");
        fs::write(&secret_bad, ":::not valid yaml\n\t[\n")?;
        let escaping_bad = inner.path().join("escape_bad.yaml");
        symlink(&secret_bad, &escaping_bad)?;
        assert!(matches!(
            norm.load_glossary_from_path(&escaping_bad),
            Err(IndexTtsError::Config { .. })
        ));

        // 3. Relative path containing `..` to a symlink is still blocked before touching disk.
        assert!(matches!(
            norm.load_glossary_from_path(Path::new("../escape_bad.yaml")),
            Err(IndexTtsError::Validation {
                field: "glossary_path",
                ..
            })
        ));
    }
    Ok(())
}

#[test]
fn adv_glossary_disk_roundtrip_with_dotted_keys_via_frontend_from_model_dir() -> TestResult {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("multilingual_zh_ja_yue_char_del.tiktoken"),
        build_byte_level_vocab_text(),
    )?;
    fs::write(
        dir.path().join("glossary.yaml"),
        "Node.js:\n  zh: 节点杰斯\nVue.js: 维优杰斯\nASP.NET: 微软网络\nC++: 西加加\n",
    )?;

    let fe = Frontend::from_model_dir(dir.path(), 256, true, None)?;
    let prepared = fe.prepare_text("使用 Node.js、Vue.js、ASP.NET 和 C++ 开发！", "zh", 120);
    assert!(prepared.normalized.contains("节点杰斯"));
    assert!(prepared.normalized.contains("维优杰斯"));
    assert!(prepared.normalized.contains("微软网络"));
    assert!(prepared.normalized.contains("西加加"));
    assert_eq!(prepared.segments.len(), 1);
    assert!(!prepared.segments[0].tokens.is_empty());
    Ok(())
}

// ============================================================================
// Section C: Acoustic DSP Physics (10 tests)
// ============================================================================

#[test]
fn adv_dsp_resample_silence_zero_dc_across_all_rate_pairs() -> TestResult {
    let silence = vec![0.0_f32; 4_800];
    for (from_sr, to_sr) in [
        (48_000_u32, 22_050_u32),
        (48_000, 16_000),
        (24_000, 22_050),
        (22_050, 16_000),
        (16_000, 22_050),
        (8_000, 48_000),
    ] {
        let out = resample_sinc_hann(&silence, from_sr, to_sr)?;
        assert!(!out.is_empty());
        let max_abs = out.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert_eq!(
            max_abs, 0.0,
            "silence resampling {from_sr}->{to_sr} must produce exact 0.0, got max_abs={max_abs}"
        );
    }
    Ok(())
}

#[test]
fn adv_dsp_resample_passband_flatness_vs_stopband_aliasing_rejection() -> TestResult {
    // Passband tone (1 kHz) well inside 16 kHz Nyquist (8 kHz) vs stopband tone (11 kHz > 8 kHz)
    let pass_in = synth_sine(48_000, 1_000.0, 0.5, 0.5);
    let stop_in = synth_sine(48_000, 11_000.0, 0.5, 0.5);

    let pass_out = resample_sinc_hann_with_params(&pass_in, 48_000, 16_000, 6, 0.99)?;
    let stop_out = resample_sinc_hann_with_params(&stop_in, 48_000, 16_000, 6, 0.99)?;

    // Measure interior steady-state RMS (exclude edge transients).
    let pass_in_rms = rms(&pass_in[2_400..pass_in.len() - 2_400]);
    let pass_out_rms = rms(&pass_out[800..pass_out.len() - 800]);
    let stop_out_rms = rms(&stop_out[800..stop_out.len() - 800]);

    let pass_gain_db = 20.0 * (pass_out_rms / pass_in_rms).log10();
    let stop_atten_db = 20.0 * (pass_in_rms / stop_out_rms.max(1e-12)).log10();

    assert!(
        pass_gain_db.abs() < 0.5,
        "1 kHz passband must be flat within 0.5 dB, got {pass_gain_db:.3} dB"
    );
    assert!(
        stop_atten_db > 35.0,
        "11 kHz stopband must be attenuated > 35 dB when downsampling 48k->16k, got \
         {stop_atten_db:.2} dB"
    );
    Ok(())
}

#[test]
fn adv_dsp_resample_parseval_energy_conservation_and_monotonic_scaling() -> TestResult {
    let base = synth_sine(24_000, 440.0, 0.25, 1.0);
    let base_out = resample_sinc_hann(&base, 24_000, 16_000)?;
    let base_rms = rms(&base_out[400..base_out.len() - 400]);

    let mut prev_rms = 0.0_f32;
    for scale in [0.1_f32, 0.25, 0.5, 1.0, 2.0] {
        let scaled: Vec<f32> = base.iter().map(|&x| x * scale).collect();
        let out = resample_sinc_hann(&scaled, 24_000, 16_000)?;
        let out_rms = rms(&out[400..out.len() - 400]);
        assert!(
            out_rms > prev_rms,
            "energy must scale strictly monotonically"
        );
        let rel_err = (out_rms - base_rms * scale).abs() / (base_rms * scale);
        assert!(
            rel_err < 1e-4,
            "linear scaling violated at scale={scale}: rel_err={rel_err}"
        );
        prev_rms = out_rms;
    }
    Ok(())
}

#[test]
fn adv_dsp_resample_zero_one_sample_and_invalid_params_resilience() -> TestResult {
    assert!(resample_sinc_hann(&[], 24_000, 16_000)?.is_empty());

    let one = resample_sinc_hann(&[0.5_f32], 24_000, 16_000)?;
    assert_eq!(one.len(), 1);
    assert!(one[0].is_finite());

    let one_up = resample_sinc_hann(&[0.5_f32], 16_000, 48_000)?;
    assert_eq!(one_up.len(), 3);
    assert!(one_up.iter().all(|v| v.is_finite()));

    for (orig, new, width, rolloff) in [
        (0, 16_000, 6, 0.99),
        (16_000, 0, 6, 0.99),
        (16_000, 22_050, 0, 0.99),
        (16_000, 22_050, 6, 0.0),
        (16_000, 22_050, 6, -0.5),
        (16_000, 22_050, 6, 1.01),
        (16_000, 22_050, 6, f64::NAN),
        (16_000, 22_050, 6, f64::INFINITY),
    ] {
        let res = resample_sinc_hann_with_params(&[0.1; 16], orig, new, width, rolloff);
        assert!(
            matches!(res, Err(IndexTtsError::Dsp { .. })),
            "expected Dsp error for ({orig}, {new}, {width}, {rolloff})"
        );
    }
    Ok(())
}

#[test]
fn adv_dsp_resample_nan_and_inf_input_does_not_panic() -> TestResult {
    let mut poisoned = vec![0.0_f32; 256];
    poisoned[10] = f32::NAN;
    poisoned[80] = f32::INFINITY;
    poisoned[150] = f32::NEG_INFINITY;

    let out = resample_sinc_hann_with_params(&poisoned, 24_000, 16_000, 6, 0.99)?;
    assert_eq!(out.len(), 171);
    // Clean tail well past kernel width remains finite.
    assert!(out[out.len() - 1].is_finite());
    Ok(())
}

#[test]
fn adv_dsp_mel_silence_exact_log_floor_and_zero_dc() -> TestResult {
    let silence = vec![0.0_f32; 22_050];
    let mel = mel_spectrogram(&silence)?;
    assert_eq!(mel.num_mels, 80);
    assert_eq!(mel.num_frames, 86);
    assert_eq!(mel.data.len(), 80 * 86);

    let floor_ln = 1e-5_f32.ln();
    for (idx, &val) in mel.data.iter().enumerate() {
        assert!(val.is_finite(), "mel[{idx}] is not finite");
        assert!(
            (val - floor_ln).abs() < 1e-3,
            "silence mel[{idx}] = {val} deviated from log floor {floor_ln}"
        );
    }
    // Every frame in a given mel bin must be bit-identical on constant silence.
    for m in 0..mel.num_mels {
        let row = &mel.data[m * mel.num_frames..(m + 1) * mel.num_frames];
        assert!(row.iter().all(|&v| (v - row[0]).abs() < 1e-6));
    }
    Ok(())
}

#[test]
fn adv_dsp_mel_energy_monotonicity_across_amplitude_sweep() -> TestResult {
    let mut prev_mean = f64::NEG_INFINITY;
    for amp in [0.001_f32, 0.01, 0.05, 0.2, 0.8] {
        let tone = synth_sine(22_050, 1_000.0, 0.25, amp);
        let mel = mel_spectrogram(&tone)?;
        #[allow(clippy::cast_precision_loss)]
        let mean_log_energy: f64 =
            mel.data.iter().map(|&v| f64::from(v)).sum::<f64>() / (mel.data.len() as f64);
        assert!(
            mean_log_energy > prev_mean,
            "mel energy not strictly monotonic at amp={amp}: {mean_log_energy} <= {prev_mean}"
        );
        prev_mean = mean_log_energy;
    }
    Ok(())
}

#[test]
fn adv_dsp_mel_frequency_selectivity_low_mid_high_tones() -> TestResult {
    let mut peak_bins = Vec::new();
    for freq_hz in [300.0_f32, 2_000.0, 7_000.0] {
        let tone = synth_sine(22_050, freq_hz, 0.3, 0.5);
        let mel = mel_spectrogram(&tone)?;
        let mid_frame = mel.num_frames / 2;
        let mut best_bin = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for m in 0..mel.num_mels {
            let val = mel.data[m * mel.num_frames + mid_frame];
            if val > best_val {
                best_val = val;
                best_bin = m;
            }
        }
        peak_bins.push(best_bin);
    }
    assert!(
        peak_bins[0] < peak_bins[1] && peak_bins[1] < peak_bins[2],
        "expected strictly ascending peak mel bins for 300/2000/7000 Hz, got {peak_bins:?}"
    );
    Ok(())
}

#[test]
fn adv_dsp_mel_short_boundary_384_reject_385_accept_and_nan_inf_resilience() -> TestResult {
    for len in [0_usize, 1, 2, 100, MEL_REFLECT_PAD] {
        let err = mel_spectrogram(&vec![0.0_f32; len]);
        assert!(
            matches!(err, Err(IndexTtsError::Dsp { .. })),
            "expected Dsp error for len={len}"
        );
    }

    // Exact minimum accepted length: MEL_REFLECT_PAD + 1 (385 samples) -> 1 frame.
    let min_ok = mel_spectrogram(&vec![0.0_f32; MEL_REFLECT_PAD + 1])?;
    assert_eq!(min_ok.num_mels, 80);
    assert_eq!(min_ok.num_frames, 1);

    // NaN / Inf inputs must not panic.
    let mut poisoned = vec![0.0_f32; 1_024];
    poisoned[100] = f32::NAN;
    poisoned[500] = f32::INFINITY;
    let mel = mel_spectrogram(&poisoned)?;
    assert_eq!(mel.num_mels, 80);
    Ok(())
}

#[test]
fn adv_dsp_kaldi_and_w2v_silence_energy_monotonicity_and_short_inputs() -> TestResult {
    // Fewer than 400 samples (25 ms at 16 kHz) must be rejected cleanly.
    assert!(matches!(
        kaldi_fbank(&vec![0.0_f32; 399], true),
        Err(IndexTtsError::Dsp { .. })
    ));
    assert!(matches!(
        campplus_fbank(&vec![0.0_f32; 100]),
        Err(IndexTtsError::Dsp { .. })
    ));
    assert!(matches!(
        w2v_features(&vec![0.0_f32; 100]),
        Err(IndexTtsError::Dsp { .. })
    ));

    // Pure silence -> finite, zero NaN.
    let sil = vec![0.0_f32; 8_000];
    let fb_sil = kaldi_fbank(&sil, true)?;
    assert!(fb_sil.data.iter().all(|v| v.is_finite()));
    let cp_sil = campplus_fbank(&sil)?;
    assert!(cp_sil.data.iter().all(|v| v.is_finite()));
    let w2v_sil = w2v_features(&sil)?;
    assert!(w2v_sil.input_features.iter().all(|v| v.is_finite()));

    // Amplitude sweep monotonicity on Kaldi fbank energy.
    let quiet = kaldi_fbank(&synth_sine(16_000, 800.0, 0.3, 0.01), true)?;
    let loud = kaldi_fbank(&synth_sine(16_000, 800.0, 0.3, 0.5), true)?;
    let mean_q: f64 = quiet.data.iter().map(|&v| f64::from(v)).sum::<f64>();
    let mean_l: f64 = loud.data.iter().map(|&v| f64::from(v)).sum::<f64>();
    assert!(
        mean_l > mean_q,
        "loud fbank energy must exceed quiet: {mean_l} <= {mean_q}"
    );
    Ok(())
}

// ============================================================================
// Section D: Voice Store & SpeakerContext Security & Concurrency (10 tests)
// ============================================================================

#[test]
fn adv_voice_id_cwe22_traversal_nul_unicode_and_length_exhaustion() -> TestResult {
    let max_ok = "a".repeat(64);
    assert_eq!(VoiceId::new(max_ok.clone())?.as_str(), max_ok);

    let too_long = "a".repeat(65);
    for bad in [
        "",
        " ",
        ".",
        "..",
        "../evil",
        "dir/voice",
        "dir\\voice",
        "voice\0id",
        ".hidden",
        "voice.itts_voice",
        "voice name",
        "声音",
        too_long.as_str(),
    ] {
        let res = VoiceId::new(bad);
        assert!(
            matches!(
                res,
                Err(IndexTtsError::Validation {
                    field: "voice_id",
                    ..
                })
            ),
            "expected VoiceId rejection for {bad:?}, got {res:?}"
        );
    }
    Ok(())
}

#[test]
fn adv_voice_path_cwe22_traversal_and_nul_on_save_and_load() -> TestResult {
    let ctx = make_speaker_context(4, 0.1)?;
    let oversized = "v".repeat(4_097);

    for bad in [
        "",
        "../escape.itts_voice",
        "a/../../escape.itts_voice",
        "voice\0.itts_voice",
        oversized.as_str(),
    ] {
        assert!(
            matches!(
                ctx.save_to_path(Path::new(bad)),
                Err(IndexTtsError::Validation {
                    field: "voice_path",
                    ..
                })
            ),
            "save_to_path must reject {bad:?}"
        );
        assert!(
            matches!(
                SpeakerContext::load_from_path(Path::new(bad)),
                Err(IndexTtsError::Validation {
                    field: "voice_path",
                    ..
                })
            ),
            "load_from_path must reject {bad:?}"
        );
        assert!(validate_safe_file_path(Path::new(bad), "test").is_err());
    }
    Ok(())
}

#[test]
fn adv_speaker_context_corrupt_truncated_and_garbage_safetensors() -> TestResult {
    let valid_ctx = make_speaker_context(6, 0.25)?;
    let valid_bytes = valid_ctx.to_safetensors_bytes()?;

    // Empty, short header, u64::MAX header length, and random garbage.
    let mut huge_hdr = vec![0xFF_u8; 16];
    huge_hdr[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    for bad in [
        Vec::new(),
        vec![0_u8; 7],
        vec![0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01, 0x02, 0x03, 0x04],
        huge_hdr,
    ] {
        assert!(
            matches!(
                SpeakerContext::from_safetensors_bytes(&bad),
                Err(IndexTtsError::WeightLoad { .. })
            ),
            "corrupt payload len={} must be rejected",
            bad.len()
        );
    }

    // Systematic truncation cuts from 10% through 95% of a valid `.itts_voice`.
    for pct in [10_usize, 25, 50, 75, 90, 95] {
        let cut = (valid_bytes.len() * pct) / 100;
        assert!(
            SpeakerContext::from_safetensors_bytes(&valid_bytes[..cut]).is_err(),
            "truncated .itts_voice at {pct}% ({cut} bytes) must be rejected"
        );
    }
    Ok(())
}

#[test]
fn adv_speaker_context_tampered_tensor_shapes_and_zero_frames() -> TestResult {
    let valid_conds = f32_le_bytes(&vec![0.0_f32; CONDS_FRAMES * CONDS_DIM]);
    let valid_prompt = f32_le_bytes(&vec![0.0_f32; 4 * PROMPT_CONDITION_DIM]);
    let valid_mel = f32_le_bytes(&vec![0.0_f32; REF_MEL_BINS * 4]);
    let valid_style = f32_le_bytes(&vec![0.0_f32; STYLE_DIM]);

    // 1. Wrong conds shape [1, 2, 1280]
    let bad_conds = f32_le_bytes(&vec![0.0_f32; 2 * CONDS_DIM]);
    let bytes = safetensors::serialize(
        [
            (
                "conds",
                TensorView::new(Dtype::F32, vec![1, 2, CONDS_DIM], &bad_conds)?,
            ),
            (
                "prompt_condition",
                TensorView::new(Dtype::F32, vec![1, 4, PROMPT_CONDITION_DIM], &valid_prompt)?,
            ),
            (
                "ref_mel",
                TensorView::new(Dtype::F32, vec![1, REF_MEL_BINS, 4], &valid_mel)?,
            ),
            (
                "style",
                TensorView::new(Dtype::F32, vec![1, STYLE_DIM], &valid_style)?,
            ),
        ],
        None,
    )?;
    assert!(matches!(
        SpeakerContext::from_safetensors_bytes(&bytes),
        Err(IndexTtsError::WeightLoad { .. })
    ));

    // 2. Zero prompt frames [1, 0, 512]
    let bytes_zero = safetensors::serialize(
        [
            (
                "conds",
                TensorView::new(Dtype::F32, vec![1, CONDS_FRAMES, CONDS_DIM], &valid_conds)?,
            ),
            (
                "prompt_condition",
                TensorView::new(Dtype::F32, vec![1, 0, PROMPT_CONDITION_DIM], &[])?,
            ),
            (
                "ref_mel",
                TensorView::new(Dtype::F32, vec![1, REF_MEL_BINS, 0], &[])?,
            ),
            (
                "style",
                TensorView::new(Dtype::F32, vec![1, STYLE_DIM], &valid_style)?,
            ),
        ],
        None,
    )?;
    assert!(matches!(
        SpeakerContext::from_safetensors_bytes(&bytes_zero),
        Err(IndexTtsError::WeightLoad { .. })
    ));

    // 3. Mismatched ref_mel frame count [1, 80, 5] vs prompt_condition [1, 4, 512]
    let bad_mel = f32_le_bytes(&vec![0.0_f32; REF_MEL_BINS * 5]);
    let bytes_mismatch = safetensors::serialize(
        [
            (
                "conds",
                TensorView::new(Dtype::F32, vec![1, CONDS_FRAMES, CONDS_DIM], &valid_conds)?,
            ),
            (
                "prompt_condition",
                TensorView::new(Dtype::F32, vec![1, 4, PROMPT_CONDITION_DIM], &valid_prompt)?,
            ),
            (
                "ref_mel",
                TensorView::new(Dtype::F32, vec![1, REF_MEL_BINS, 5], &bad_mel)?,
            ),
            (
                "style",
                TensorView::new(Dtype::F32, vec![1, STYLE_DIM], &valid_style)?,
            ),
        ],
        None,
    )?;
    assert!(matches!(
        SpeakerContext::from_safetensors_bytes(&bytes_mismatch),
        Err(IndexTtsError::WeightLoad { .. })
    ));

    // 4. Missing required `style` tensor
    let bytes_missing = safetensors::serialize(
        [
            (
                "conds",
                TensorView::new(Dtype::F32, vec![1, CONDS_FRAMES, CONDS_DIM], &valid_conds)?,
            ),
            (
                "prompt_condition",
                TensorView::new(Dtype::F32, vec![1, 4, PROMPT_CONDITION_DIM], &valid_prompt)?,
            ),
            (
                "ref_mel",
                TensorView::new(Dtype::F32, vec![1, REF_MEL_BINS, 4], &valid_mel)?,
            ),
        ],
        None,
    )?;
    assert!(matches!(
        SpeakerContext::from_safetensors_bytes(&bytes_missing),
        Err(IndexTtsError::WeightLoad { .. })
    ));
    Ok(())
}

#[test]
fn adv_speaker_context_tampered_dtypes_f16_bf16_i32_f64_u8() -> TestResult {
    let valid_conds = f32_le_bytes(&vec![0.0_f32; CONDS_FRAMES * CONDS_DIM]);
    let valid_prompt = f32_le_bytes(&vec![0.0_f32; 4 * PROMPT_CONDITION_DIM]);
    let valid_mel = f32_le_bytes(&vec![0.0_f32; REF_MEL_BINS * 4]);

    for (dtype, elem_bytes) in [
        (Dtype::F16, 2_usize),
        (Dtype::BF16, 2),
        (Dtype::I32, 4),
        (Dtype::F64, 8),
        (Dtype::U8, 1),
    ] {
        let bad_style = vec![0_u8; STYLE_DIM * elem_bytes];
        let bytes = safetensors::serialize(
            [
                (
                    "conds",
                    TensorView::new(Dtype::F32, vec![1, CONDS_FRAMES, CONDS_DIM], &valid_conds)?,
                ),
                (
                    "prompt_condition",
                    TensorView::new(Dtype::F32, vec![1, 4, PROMPT_CONDITION_DIM], &valid_prompt)?,
                ),
                (
                    "ref_mel",
                    TensorView::new(Dtype::F32, vec![1, REF_MEL_BINS, 4], &valid_mel)?,
                ),
                (
                    "style",
                    TensorView::new(dtype, vec![1, STYLE_DIM], &bad_style)?,
                ),
            ],
            None,
        )?;
        assert!(
            matches!(
                SpeakerContext::from_safetensors_bytes(&bytes),
                Err(IndexTtsError::WeightLoad { .. })
            ),
            "tampered dtype {dtype:?} must be rejected"
        );
    }
    Ok(())
}

#[test]
fn adv_speaker_context_tampered_metadata_version_and_alpha() -> TestResult {
    let valid_conds = f32_le_bytes(&vec![0.0_f32; CONDS_FRAMES * CONDS_DIM]);
    let valid_prompt = f32_le_bytes(&vec![0.0_f32; 4 * PROMPT_CONDITION_DIM]);
    let valid_mel = f32_le_bytes(&vec![0.0_f32; REF_MEL_BINS * 4]);
    let valid_style = f32_le_bytes(&vec![0.0_f32; STYLE_DIM]);

    for (key, val) in [
        ("format_version", "2"),
        ("format_version", "0"),
        ("format_version", ""),
        ("emo_alpha", "not_a_number"),
        ("emo_alpha", "2.01"),
        ("emo_alpha", "-0.1"),
        ("emo_alpha", "NaN"),
        ("emo_alpha", "inf"),
    ] {
        let mut meta = HashMap::new();
        meta.insert("format_version".to_owned(), "1".to_owned());
        meta.insert(key.to_owned(), val.to_owned());

        let bytes = safetensors::serialize(
            [
                (
                    "conds",
                    TensorView::new(Dtype::F32, vec![1, CONDS_FRAMES, CONDS_DIM], &valid_conds)?,
                ),
                (
                    "prompt_condition",
                    TensorView::new(Dtype::F32, vec![1, 4, PROMPT_CONDITION_DIM], &valid_prompt)?,
                ),
                (
                    "ref_mel",
                    TensorView::new(Dtype::F32, vec![1, REF_MEL_BINS, 4], &valid_mel)?,
                ),
                (
                    "style",
                    TensorView::new(Dtype::F32, vec![1, STYLE_DIM], &valid_style)?,
                ),
            ],
            Some(meta),
        )?;
        assert!(
            SpeakerContext::from_safetensors_bytes(&bytes).is_err(),
            "tampered metadata {key}={val:?} must be rejected"
        );
    }
    Ok(())
}

#[test]
fn adv_speaker_context_non_finite_values_in_each_tensor_slot() -> TestResult {
    let p = NonZeroUsize::new(4).ok_or("non-zero")?;
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for slot in 0_usize..4 {
            let mut conds = vec![0.0_f32; CONDS_FRAMES * CONDS_DIM];
            let mut prompt = vec![0.0_f32; 4 * PROMPT_CONDITION_DIM];
            let mut mel = vec![0.0_f32; REF_MEL_BINS * 4];
            let mut style = vec![0.0_f32; STYLE_DIM];

            match slot {
                0 => conds[17] = bad_val,
                1 => prompt[17] = bad_val,
                2 => mel[17] = bad_val,
                _ => style[17] = bad_val,
            }

            // 1. Direct constructor rejects.
            assert!(
                matches!(
                    SpeakerContext::new(
                        conds.clone(),
                        prompt.clone(),
                        mel.clone(),
                        style.clone(),
                        p,
                        VoiceMetadata::default(),
                    ),
                    Err(IndexTtsError::Validation { .. })
                ),
                "constructor must reject {bad_val} in slot {slot}"
            );

            // 2. Deserialization from tampered safetensors also rejects.
            let cb = f32_le_bytes(&conds);
            let pb = f32_le_bytes(&prompt);
            let mb = f32_le_bytes(&mel);
            let sb = f32_le_bytes(&style);
            let bytes = safetensors::serialize(
                [
                    (
                        "conds",
                        TensorView::new(Dtype::F32, vec![1, CONDS_FRAMES, CONDS_DIM], &cb)?,
                    ),
                    (
                        "prompt_condition",
                        TensorView::new(Dtype::F32, vec![1, 4, PROMPT_CONDITION_DIM], &pb)?,
                    ),
                    (
                        "ref_mel",
                        TensorView::new(Dtype::F32, vec![1, REF_MEL_BINS, 4], &mb)?,
                    ),
                    (
                        "style",
                        TensorView::new(Dtype::F32, vec![1, STYLE_DIM], &sb)?,
                    ),
                ],
                None,
            )?;
            assert!(
                matches!(
                    SpeakerContext::from_safetensors_bytes(&bytes),
                    Err(IndexTtsError::Validation { .. })
                ),
                "deserializer must reject {bad_val} in slot {slot}"
            );
        }
    }
    Ok(())
}

#[test]
fn adv_voice_store_8_thread_concurrent_read_write_delete_zero_ghosts() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = Arc::new(VoiceStore::new(dir.path())?);

    let mut handles = Vec::with_capacity(8);
    for tid in 0_usize..8 {
        let store_ref = Arc::clone(&store);
        handles.push(thread::spawn(move || -> Result<(), String> {
            for round in 0_usize..10 {
                let vid_str = format!("worker_{tid}_v{}", round % 3);
                let id = VoiceId::new(vid_str).map_err(|e| e.to_string())?;
                #[allow(clippy::cast_precision_loss)]
                let ctx = make_speaker_context(4 + (round % 4), (tid as f32) * 0.1)
                    .map_err(|e| e.to_string())?;

                store_ref
                    .register(id.clone(), ctx)
                    .map_err(|e| e.to_string())?;
                let loaded = store_ref.get(&id).map_err(|e| e.to_string())?;
                assert_eq!(loaded.prompt_frames.get(), 4 + (round % 4));
                let info = store_ref.inspect(&id).map_err(|e| e.to_string())?;
                assert_eq!(info.voice_id, id.as_str());
                let _ = store_ref.list().map_err(|e| e.to_string())?;
            }
            // Clean up all voices owned by this worker thread.
            for slot in 0_usize..3 {
                let id =
                    VoiceId::new(format!("worker_{tid}_v{slot}")).map_err(|e| e.to_string())?;
                let _ = store_ref.remove(&id).map_err(|e| e.to_string())?;
            }
            Ok(())
        }));
    }

    for h in handles {
        let res = h.join().map_err(|_| "worker thread panicked")?;
        res.map_err(|msg| format!("worker failed: {msg}"))?;
    }

    // Zero ghost files left on disk and empty store listing.
    assert!(store.list()?.is_empty());
    let disk_entries: Vec<PathBuf> = fs::read_dir(dir.path())?
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .collect();
    assert!(
        disk_entries.is_empty(),
        "expected zero ghost files after cleanup, found: {disk_entries:?}"
    );
    Ok(())
}

#[test]
fn adv_voice_store_ignores_foreign_files_and_corrupt_sidecars_in_list() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = VoiceStore::new(dir.path())?;

    let valid_b = VoiceId::new("beta_spk")?;
    let valid_a = VoiceId::new("alpha_spk")?;
    store.register(valid_b, make_speaker_context(5, 0.2)?)?;
    store.register(valid_a, make_speaker_context(7, 0.3)?)?;

    // Plant foreign files, invalid-slug `.itts_voice`, and corrupt `.itts_voice`.
    fs::write(dir.path().join("notes.txt"), "not a voice")?;
    fs::write(dir.path().join("bad name.itts_voice"), "invalid slug")?;
    fs::write(dir.path().join("corrupt_spk.itts_voice"), b"garbage bytes")?;

    let listed = store.list()?;
    let ids: Vec<&str> = listed.iter().map(|e| e.voice_id.as_str()).collect();
    assert_eq!(ids, vec!["alpha_spk", "beta_spk"]);

    let corrupt_id = VoiceId::new("corrupt_spk")?;
    assert!(matches!(
        store.get(&corrupt_id),
        Err(IndexTtsError::WeightLoad { .. })
    ));
    Ok(())
}

#[test]
fn adv_voice_store_cross_instance_cache_invalidation_under_rapid_overwrites() -> TestResult {
    let dir = tempfile::tempdir()?;
    let writer = VoiceStore::new(dir.path())?;
    let reader = VoiceStore::new(dir.path())?;
    let id = VoiceId::new("rotating_voice")?;

    for frames in [4_usize, 9, 15, 6, 12] {
        #[allow(clippy::cast_precision_loss)]
        writer.register(
            id.clone(),
            make_speaker_context(frames, frames as f32 * 0.05)?,
        )?;
        let seen = reader.get(&id)?;
        assert_eq!(
            seen.prompt_frames.get(),
            frames,
            "reader cache failed to invalidate on overwrite to {frames} frames"
        );
    }

    assert!(writer.remove(&id)?);
    assert!(matches!(
        reader.get(&id),
        Err(IndexTtsError::VoiceNotFound { .. })
    ));
    // Double remove returns Ok(false).
    assert!(!writer.remove(&id)?);
    Ok(())
}
