//! Strictly orthogonal deep end-to-end integration tests for `index-tts-rs-core`
//! (Domain D31 of `clade:VP-50`).
//!
//! Zero overlap with `index_tts_e2e.rs` and `end_to_end_pipeline.rs`. Covers deep
//! multilingual normalization, pronunciation & BPE token-budget invariants, multi-format
//! WAV/DSP pipelines, Viterbi forced alignment & phone splitting, synthetic `EmoMatrix`/
//! `SpkProjWeights`/`SafeTensorsLoader`/`.itts_voice` corruption & filtering guards,
//! sampler mathematical invariants, and macOS Metal `compute_rope_freqs` / `seg_pool_100`.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::{collections::HashMap, io::Cursor, path::PathBuf};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use hound::{SampleFormat, WavSpec, WavWriter};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use tensa_index_tts::core::{
    CfgRate, CfmParams, DurationFactor, EmoAlpha, EngineConfig, Language, RepetitionPenalty,
    SampleRate, SamplerRng, SamplingParams, SeenTokenBitSet, SpeakerContext, SpeakerSource,
    SpeechContext, SynthesisRequest, SynthesisText, Temperature, TopK, TopP, VoiceExtractRequest,
    VoiceId, VoiceStore,
    align::{
        ALIGNER_NAME, ALIGNER_VERSION, AlignmentOutput, AlignmentQuality, AlignmentRequest,
        AlignmentTimings, Attention, CODE_FRAME_SECS, Conditioning, Interval, MAX_ALIGN_CODES,
        MIN_ALIGN_SECS, Recording, SpanTiming, TextMap, align_segment, decode_tokens,
        phones::{PhoneKind, SpokenText, split_phones, split_syllable, word_phones},
    },
    config::{EmotionVector, validate_safe_file_path},
    dsp::{
        audio::{DecodeLimits, decode_audio_file_with},
        campplus_fbank, cosine_similarity_and_max_diff, decode_audio_bytes, encode_wav_i16_bytes,
        f32_to_pcm_i16, kaldi_fbank, mel_spectrogram,
        resample::resample_sinc_hann_with_params,
        resample_sinc_hann, slaney_mel_basis, w2v_features, write_wav_i16_file,
    },
    frontend::{
        Frontend, GlossaryEntry, PreparedSegment, TextNormalizer, TiktokenTokenizer, TokenSpan,
        apply_pronunciation_annotations, clean_punctuation, correct_pinyin, is_kana,
        split_atomic_pieces, uppercase_special_tokens,
    },
    models::{
        ModelWeightKind, SafeTensorsLoader, SpkProjWeights, nearest_expand_indices,
        resolve_model_dir, sample_next_token,
    },
    voice::{
        CONDS_DIM, CONDS_FRAMES, EMO_PROTOTYPE_COUNTS, EMO_PROTOTYPE_ROWS, EmoMatrix,
        PROMPT_CONDITION_DIM, REF_MEL_BINS, STYLE_DIM,
    },
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn build_byte_level_vocab(extra_merges: &[(&[u8], u32)]) -> String {
    let mut lines = String::new();
    for b in 0_u8..=255_u8 {
        let encoded = BASE64_STANDARD.encode([b]);
        lines.push_str(&format!("{encoded} {}\n", u32::from(b) + 10));
    }
    for &(bytes, rank) in extra_merges {
        let encoded = BASE64_STANDARD.encode(bytes);
        lines.push_str(&format!("{encoded} {rank}\n"));
    }
    lines
}

fn synth_sine(sr: u32, freq: f32, secs: f32, amp: f32) -> Vec<f32> {
    let n = (sr as f32 * secs).round() as usize;
    (0..n)
        .map(|i| (std::f32::consts::TAU * freq * i as f32 / sr as f32).sin() * amp)
        .collect()
}

fn make_npy_f32(shape: &[usize], data: &[f32]) -> Vec<u8> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let parts: Vec<String> = shape.iter().map(usize::to_string).collect();
        format!("({})", parts.join(", "))
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    // Pad header so (10 + header_len) is divisible by 64 and ends with '\n'.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut central = Vec::new();
    for &(name, data) in entries {
        let local_offset = buf.len() as u32;
        let name_bytes = name.as_bytes();
        // Local file header (method 0 = stored)
        buf.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        buf.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        buf.extend_from_slice(&0_u16.to_le_bytes()); // flags
        buf.extend_from_slice(&0_u16.to_le_bytes()); // compression = stored
        buf.extend_from_slice(&0_u16.to_le_bytes()); // mod time
        buf.extend_from_slice(&0_u16.to_le_bytes()); // mod date
        buf.extend_from_slice(&0_u32.to_le_bytes()); // crc32 (unchecked for stored test fixture)
        buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        buf.extend_from_slice(name_bytes);
        buf.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        central.extend_from_slice(&20_u16.to_le_bytes());
        central.extend_from_slice(&20_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u32.to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u32.to_le_bytes());
        central.extend_from_slice(&local_offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }
    let cd_offset = buf.len() as u32;
    let cd_size = central.len() as u32;
    buf.extend_from_slice(&central);

    // End of central directory record
    buf.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    buf.extend_from_slice(&0_u16.to_le_bytes());
    buf.extend_from_slice(&0_u16.to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_offset.to_le_bytes());
    buf.extend_from_slice(&0_u16.to_le_bytes());
    buf
}

// ============================================================================
// Group A: Deep Frontend Text Normalization, Parser & Glossary (8 tests)
// ============================================================================

#[test]
fn deep_e2e_normalizer_chinese_integer_scales_zero_leading_wan_and_large_digit_fallback() {
    let norm = TextNormalizer::new(false);
    assert_eq!(norm.normalize("零是0"), "零是零");
    assert_eq!(norm.normalize("共10个"), "共十个");
    assert_eq!(norm.normalize("共15个"), "共十五个");
    assert_eq!(norm.normalize("共20个"), "共二十个");
    assert_eq!(norm.normalize("共105个"), "共一百零五个");
    assert_eq!(norm.normalize("共1005个"), "共一千零五个");
    assert_eq!(norm.normalize("共10000个"), "共一万个");
    assert_eq!(norm.normalize("共10005个"), "共一万零五个");
    assert_eq!(norm.normalize("共12345个"), "共一万二千三百四十五个");
    // Leading-zero codes are read digit-by-digit.
    assert_eq!(norm.normalize("编号007"), "编号零零七");
    // >= 100,000,000 falls back to digit-by-digit reading.
    assert_eq!(norm.normalize("号码123456789"), "号码一二三四五六七八九");
    // Decimals & percentages.
    assert_eq!(norm.normalize("圆周率3.14159"), "圆周率三点一四一五九");
    assert_eq!(
        norm.normalize("增长0.5%到100%"),
        "增长百分之零点五到百分之一百"
    );
}

#[test]
fn deep_e2e_normalizer_english_numbers_thousands_hundreds_decimals_and_large_fallback() {
    let norm = TextNormalizer::new(false);
    assert_eq!(norm.normalize("count 0"), "count zero");
    assert_eq!(norm.normalize("count 19"), "count nineteen");
    assert_eq!(norm.normalize("count 42"), "count forty two");
    assert_eq!(norm.normalize("count 100"), "count one hundred");
    assert_eq!(norm.normalize("count 101"), "count one hundred one");
    assert_eq!(norm.normalize("count 1000"), "count one thousand");
    assert_eq!(
        norm.normalize("count 1234"),
        "count one thousand two hundred thirty four"
    );
    assert_eq!(
        norm.normalize("count 1000000"),
        "count one zero zero zero zero zero zero"
    );
    assert_eq!(norm.normalize("pi is 3.14"), "pi is three point one four");
    assert_eq!(
        norm.normalize("rate 0.25%"),
        "rate zero point two five percent"
    );
}

#[test]
fn deep_e2e_normalizer_english_contractions_case_insensitive_and_boundaries() {
    let norm = TextNormalizer::new(false);
    let out = norm.normalize(
        "What's up? WHERE'S it? Who's here? There's hope, it's fine, she's ready, he's back, \
         that's true, this's ok, cat's toy.",
    );
    for expected in [
        "What is up?",
        "WHERE is it?",
        "Who is here?",
        "There is hope",
        "it is fine",
        "she is ready",
        "he is back",
        "that is true",
        "this is ok",
    ] {
        assert!(out.contains(expected), "missing `{expected}` in `{out}`");
    }
    // Possessive `cat's` is not a wh/pronoun contraction and must not become `cat is`.
    assert!(out.contains("cat's toy"), "got: {out}");
}

#[test]
fn deep_e2e_normalizer_tech_terms_cjk_names_emails_and_pinyin_protection() {
    let norm = TextNormalizer::new(false);
    // Email triggers Chinese mode.
    assert!(norm.use_chinese("alice@example.com"));
    // Hyphenated tech terms preserve their hyphens (numbers inside still verbalize).
    let tech = norm.normalize("We use Alpha-Beta-Gamma and IndexTTS-2.5.");
    assert!(tech.contains("Alpha-Beta-Gamma"), "got: {tech}");
    assert!(tech.contains("IndexTTS-two point five"), "got: {tech}");

    // CJK foreign name with middot is restored and normalized cleanly.
    let name = norm.normalize("卡尔·马克思发表了演说");
    assert!(name.contains("卡尔-马克思"), "got: {name}");

    // Bare pinyin tones in Chinese text are preserved and j/q/x u->v corrected (not verbalized as
    // numbers).
    let py = norm.normalize("发音是 ju1 和 qu2");
    assert!(py.contains("JV1") && py.contains("QV2"), "got: {py}");
}

#[test]
fn deep_e2e_normalizer_glossary_longest_match_case_insensitive_and_disk_load() -> TestResult {
    let mut norm = TextNormalizer::new(true);
    let yaml = concat!(
        "IndexTTS:\n  zh: 索引语音\n  en: index speech\n",
        "IndexTTS-Pro:\n  zh: 专业版引擎\n  en: pro engine\n",
        "CUDA: compute device\n",
    );
    norm.load_glossary_from_yaml_str(yaml)?;

    // Longest-first order ensures `IndexTTS-Pro` beats shorter prefix `IndexTTS`.
    let zh = norm.normalize("测试 indextts-pro 与 IndexTTS 在 cuda 上");
    assert!(zh.contains("专业版引擎"), "got: {zh}");
    assert!(zh.contains("索引语音"), "got: {zh}");
    assert!(zh.contains("compute device"), "got: {zh}");

    // GlossaryEntry::resolve falls back to original term for unmapped language.
    let entry = GlossaryEntry::Localized(HashMap::from([("zh".to_owned(), "中文".to_owned())]));
    assert_eq!(entry.resolve("zh", "TERM"), "中文");
    assert_eq!(entry.resolve("ja", "TERM"), "TERM");

    // Disabled glossary leaves terms untouched.
    let mut disabled = norm.clone();
    disabled.enable_glossary = false;
    assert!(!disabled.normalize("测试 IndexTTS").contains("索引语音"));

    // Disk load returns Ok(false) when absent and Ok(true) when present.
    let dir = tempfile::tempdir()?;
    let missing = dir.path().join("absent.yaml");
    assert!(!norm.load_glossary_from_path(&missing)?);
    let present = dir.path().join("glossary.yaml");
    std::fs::write(&present, "TTS: text to speech\n")?;
    assert!(norm.load_glossary_from_path(&present)?);
    assert_eq!(norm.normalize("Hello TTS"), "Hello text to speech");
    Ok(())
}

#[test]
fn deep_e2e_clean_punctuation_zh_vs_en_mode_and_ellipsis_folding() {
    assert_eq!(clean_punctuation("a...b,,,c，，，d……e", false), "a…b…c…d…e");
    assert_eq!(clean_punctuation("cost $99", false), "cost $99");
    assert_eq!(clean_punctuation("cost $99", true), "cost .99");
    assert_eq!(
        clean_punctuation("「引」【括】(圆)《书》\n换行·破折—波浪～~；：", false),
        "'引''括''圆''书' 换行-破折-波浪--,,"
    );
}

#[test]
fn deep_e2e_parser_pronunciation_all_jqx_uv_rules_multisyllable_and_mixed_scripts() {
    for (raw, expected) in [
        ("ju1", "JV1"),
        ("qu2", "QV2"),
        ("xu3", "XV3"),
        ("jue4", "JVE4"),
        ("que1", "QVE1"),
        ("xue2", "XVE2"),
        ("juan3", "JVAN3"),
        ("quan4", "QVAN4"),
        ("xuan1", "XVAN1"),
        ("jun1", "JVN1"),
        ("qun2", "QVN2"),
        ("xun4", "XVN4"),
        ("jü4", "JV4"),
        ("qüe2", "QVE2"),
        ("xüan3", "XVAN3"),
        ("hang2", "HANG2"),
    ] {
        assert_eq!(correct_pinyin(raw), expected, "failed for {raw}");
    }

    // Multi-syllable CJK, ARPAbet English, Hiragana, Katakana overrides.
    let out = apply_pronunciation_annotations(
        "<银行|yin2 hang2>与<CPU|S IY1 P IY1 Y UW1>和<東京|トウキョウ>",
    );
    assert!(
        out.contains("<|SPECIAL_TOKEN_2|>YIN2 HANG2<|SPECIAL_TOKEN_2|>"),
        "got: {out}"
    );
    assert!(out.contains("<|SPECIAL_TOKEN_1|>S IY1 P IY1 Y UW1<|SPECIAL_TOKEN_1|>"));
    assert!(out.contains(" トウキョウ "));
    assert!(!is_kana("ひらカナ"));
    assert!(is_kana("ひらがな"));
    assert!(is_kana("カタカナ"));
}

#[test]
fn deep_e2e_parser_uppercase_special_tokens_and_nested_or_empty_atomic_pieces() {
    assert_eq!(
        uppercase_special_tokens("<|special_token_1|>a<|special_token_30|>"),
        "<|SPECIAL_TOKEN_1|>a<|SPECIAL_TOKEN_30|>"
    );
    assert!(split_atomic_pieces("").is_empty());

    // Adjacent atomic blocks with no intervening text stay cleanly separated.
    let adj =
        "<|SPECIAL_TOKEN_2|>YIN2<|SPECIAL_TOKEN_2|><|SPECIAL_TOKEN_2|>HANG2<|SPECIAL_TOKEN_2|>";
    let pieces = split_atomic_pieces(adj);
    assert_eq!(
        pieces,
        vec![
            (
                "<|SPECIAL_TOKEN_2|>YIN2<|SPECIAL_TOKEN_2|>".to_owned(),
                true
            ),
            (
                "<|SPECIAL_TOKEN_2|>HANG2<|SPECIAL_TOKEN_2|>".to_owned(),
                true
            ),
        ]
    );
}

// ============================================================================
// Group B: Tiktoken BPE Tokenizer & Frontend Token-Budget Splitting (6 tests)
// ============================================================================

#[test]
fn deep_e2e_tiktoken_bpe_merge_order_priority_and_exact_byte_offsets() -> TestResult {
    // Lower merge rank merges first: `ab` (rank 500) merges before `bc` (rank 600),
    // and then `abc` (rank 700) merges the pair `(ab, c)`.
    let vocab = build_byte_level_vocab(&[(b"ab", 500), (b"bc", 600), (b"abc", 700)]);
    let tok = TiktokenTokenizer::from_vocab_str(&vocab)?;
    let spans = tok.encode_with_offsets("abc");
    assert_eq!(
        spans,
        vec![TokenSpan {
            id: 700,
            bytes: 0..3
        }]
    );

    // If `bc` has lower rank than `ab` and only `ab`+`c` exists (not `a`+`bc`), `bc` merges first
    // leaving `(a, bc)`.
    let vocab2 = build_byte_level_vocab(&[(b"bc", 400), (b"ab", 500), (b"abc", 700)]);
    let tok2 = TiktokenTokenizer::from_vocab_str(&vocab2)?;
    let spans2 = tok2.encode_with_offsets("abc");
    assert_eq!(spans2.len(), 1);
    assert_eq!(
        spans2[0],
        TokenSpan {
            id: 700,
            bytes: 0..3
        }
    );

    // Without `abc`, `bc` wins over `ab` because 400 < 500.
    let vocab3 = build_byte_level_vocab(&[(b"bc", 400), (b"ab", 500)]);
    let tok3 = TiktokenTokenizer::from_vocab_str(&vocab3)?;
    let spans3 = tok3.encode_with_offsets("abc");
    assert_eq!(
        spans3,
        vec![
            TokenSpan {
                id: u32::from(b'a') + 10,
                bytes: 0..1
            },
            TokenSpan {
                id: 400,
                bytes: 1..3
            },
        ]
    );
    Ok(())
}

#[test]
fn deep_e2e_tiktoken_special_tokens_count_and_all_categories() -> TestResult {
    let vocab = build_byte_level_vocab(&[]);
    let tok = TiktokenTokenizer::from_vocab_str(&vocab)?;
    // 256 base + 1,673 special tokens = 1,929 total.
    assert_eq!(tok.base_vocab_size(), 256);
    assert_eq!(tok.total_vocab_size(), 256 + 1_673);

    let specials = [
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|en|>",
        "<|zh|>",
        "<|ASR|>",
        "<|HAPPY|>",
        "<|nospeech|>",
        "<|SPECIAL_TOKEN_1|>",
        "<|SPECIAL_TOKEN_30|>",
        "<|TTS/B|>",
        "<|TTS/SP13|>",
        "<|0.00|>",
        "<|30.00|>",
    ];
    for s in specials {
        let spans = tok.encode_with_offsets(s);
        assert_eq!(
            spans.len(),
            1,
            "special token {s} split unexpectedly: {spans:?}"
        );
        assert_eq!(spans[0].bytes, 0..s.len());
        assert!(spans[0].id >= 256);
    }
    Ok(())
}

#[test]
fn deep_e2e_tiktoken_whitespace_lookahead_and_contraction_pretokenization() -> TestResult {
    // Add merges for `   ` (3 spaces), ` hi`, and `'re` to verify pretoken boundaries.
    let vocab =
        build_byte_level_vocab(&[(b"   ", 400), (b"  ", 401), (b" hi", 402), (b"'re", 403)]);
    let tok = TiktokenTokenizer::from_vocab_str(&vocab)?;

    // Before non-whitespace, `\s+(?!\S)` leaves the final space to attach to `hi`.
    let spans = tok.encode_with_offsets("   hi");
    assert_eq!(
        spans,
        vec![
            TokenSpan {
                id: 401,
                bytes: 0..2
            },
            TokenSpan {
                id: 402,
                bytes: 2..5
            },
        ]
    );

    // At EOF, all 3 spaces stay together.
    let eof_spaces = tok.encode_with_offsets("   ");
    assert_eq!(
        eof_spaces,
        vec![TokenSpan {
            id: 400,
            bytes: 0..3
        }]
    );

    // Contraction `'re` is pre-tokenized as its own piece.
    let contr = tok.encode_with_offsets("we're");
    assert_eq!(
        contr.last(),
        Some(&TokenSpan {
            id: 403,
            bytes: 2..5
        })
    );
    Ok(())
}

#[test]
fn deep_e2e_tiktoken_vocab_parsing_errors_and_unsafe_path_rejection() {
    assert!(TiktokenTokenizer::from_vocab_str("").is_err());
    assert!(TiktokenTokenizer::from_vocab_str("   \n\n  ").is_err());
    assert!(TiktokenTokenizer::from_vocab_str("not_valid_base64!!! 0\n").is_err());
    assert!(TiktokenTokenizer::from_vocab_str("QQ==\n").is_err());
    assert!(TiktokenTokenizer::from_vocab_str("QQ== not_a_number\n").is_err());
    assert!(TiktokenTokenizer::from_path("../relative/escape.tiktoken").is_err());
}

#[test]
fn deep_e2e_frontend_prepare_text_language_case_folding_and_reserved_token_stripping() -> TestResult
{
    // Assign '!' -> rank 0 (START_TEXT_TOKEN) and '"' -> rank 1 (STOP_TEXT_TOKEN) to verify
    // stripping.
    let mut lines = String::new();
    for b in 0_u8..=255_u8 {
        let rank = match b {
            b'!' => 0,
            b'"' => 1,
            other => u32::from(other) + 10,
        };
        lines.push_str(&format!("{} {rank}\n", BASE64_STANDARD.encode([b])));
    }
    let tok = TiktokenTokenizer::from_vocab_str(&lines)?;
    let fe = Frontend::new(tok, TextNormalizer::new(false), 602, true);

    // English lowercases and strips IDs 0 and 1.
    let en = fe.prepare_text("Hello! \"World\"", "en", 120);
    assert_eq!(en.normalized, "hello! 'world'");
    assert_eq!(en.segments.len(), 1);
    let seg = &en.segments[0];
    assert!(seg.tokens.iter().all(|t| t.id > 1));
    assert_eq!(seg.token_ids().len(), seg.tokens.len());
    assert_eq!(&en.normalized[seg.normalized_range()], "hello! 'world'");
    // First token is `<|en|>`: wholly in prefix -> normalized_bytes is None and is_spoken is false.
    assert!(seg.normalized_bytes(&seg.tokens[0]).is_none());
    assert!(!seg.is_spoken(&seg.tokens[0]));
    assert!(seg.tokens.iter().any(|t| seg.is_spoken(t)));

    // Spanish uppercases.
    let es = fe.prepare_text("Hola Mundo", "es", 120);
    assert_eq!(es.normalized, "HOLA MUNDO");

    // Cantonese preserves original casing.
    let yue = fe.prepare_text("Hello 廣東話", "yue", 120);
    assert_eq!(yue.normalized, "Hello 廣東話");
    Ok(())
}

#[test]
fn deep_e2e_frontend_splitter_character_fallback_when_single_clause_exceeds_budget() -> TestResult {
    let vocab = build_byte_level_vocab(&[]);
    let tok = TiktokenTokenizer::from_vocab_str(&vocab)?;
    let fe = Frontend::new(tok, TextNormalizer::new(false), 602, false);

    // Unpunctuated 15-char CJK clause (45 UTF-8 bytes = 45 byte-level tokens) with tiny budget.
    let clause = "一二三四五六七八九十甲乙丙丁戊";
    let segs = fe.split_text_by_tokens(clause, 12, "<|zh|> ");
    assert!(
        segs.len() >= 3,
        "expected char-fallback split, got {segs:?}"
    );
    assert_eq!(segs.concat(), clause);
    // Budget 0 falls back to default segment budget (120) -> stays 1 segment.
    let default_segs = fe.split_text_by_tokens(clause, 0, "<|zh|> ");
    assert_eq!(default_segs, vec![clause.to_owned()]);
    Ok(())
}

// ============================================================================
// Group C: Acoustic DSP Pipelines (`audio`, `resample`, `mel`, `fbank`) (8 tests)
// ============================================================================

#[test]
fn deep_e2e_dsp_wav_pcm16_24_32_f32_and_stereo_downmix_exactness() -> TestResult {
    // Helper to encode WAV bytes with arbitrary spec via hound.
    let encode_f32_wav =
        |channels: u16, samples: &[f32]| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
            let mut cursor = Cursor::new(Vec::new());
            let spec = WavSpec {
                channels,
                sample_rate: 16_000,
                bits_per_sample: 32,
                sample_format: SampleFormat::Float,
            };
            {
                let mut w = WavWriter::new(&mut cursor, spec)?;
                for &s in samples {
                    w.write_sample(s)?;
                }
                w.finalize()?;
            }
            Ok(cursor.into_inner())
        };

    // 1. IEEE F32 stereo downmix: L=+0.6, R=-0.2 -> mono mean = +0.2.
    let stereo_bytes = encode_f32_wav(2, &[0.6, -0.2, -0.8, 0.4, 0.5, 0.5])?;
    let stereo_dec = decode_audio_bytes(&stereo_bytes, Some("wav"))?;
    assert_eq!(stereo_dec.sample_rate, 16_000);
    assert_eq!(stereo_dec.samples.len(), 3);
    assert!((stereo_dec.samples[0] - 0.2).abs() < 1e-5);
    assert!((stereo_dec.samples[1] - (-0.2)).abs() < 1e-5);
    assert!((stereo_dec.samples[2] - 0.5).abs() < 1e-5);

    // 2. 24-bit integer WAV decode.
    let mut cur24 = Cursor::new(Vec::new());
    {
        let mut w = WavWriter::new(
            &mut cur24,
            WavSpec {
                channels: 1,
                sample_rate: 24_000,
                bits_per_sample: 24,
                sample_format: SampleFormat::Int,
            },
        )?;
        w.write_sample(0_i32)?;
        w.write_sample(4_194_304_i32)?; // +0.5 in signed 24-bit
        w.write_sample(-4_194_304_i32)?; // -0.5
        w.finalize()?;
    }
    let dec24 = decode_audio_bytes(&cur24.into_inner(), Some("wav"))?;
    assert_eq!(dec24.sample_rate, 24_000);
    assert_eq!(dec24.samples.len(), 3);
    assert!((dec24.samples[1] - 0.5).abs() < 1e-4);
    assert!((dec24.samples[2] + 0.5).abs() < 1e-4);

    // 3. `f32_to_pcm_i16` clamps out-of-range and zeroes NaN/Inf.
    let pcm = f32_to_pcm_i16(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.5, -2.5, 0.5]);
    assert_eq!(pcm, vec![0, 0, 0, 32_767, -32_767, 16_383]);
    Ok(())
}

#[test]
fn deep_e2e_dsp_decode_limits_and_unsafe_path_guards() -> TestResult {
    // Empty bytes rejected.
    assert!(decode_audio_bytes(&[], Some("wav")).is_err());

    // `sample_rate == 0` falls back to 22050 Hz.
    let wav0 = encode_wav_i16_bytes(&[0, 1000, -1000, 0], 0)?;
    let dec0 = decode_audio_bytes(&wav0, Some("wav"))?;
    assert_eq!(dec0.sample_rate, 22_050);

    // Custom tight DecodeLimits enforces both byte and sample caps.
    let dir = tempfile::tempdir()?;
    let wav_path = dir.path().join("cap.wav");
    write_wav_i16_file(&wav_path, &vec![100_i16; 200], 16_000)?;
    let ok = decode_audio_file_with(&wav_path, DecodeLimits::CLIP)?;
    assert_eq!(ok.samples.len(), 200);

    let mut tight_samples = DecodeLimits::CLIP;
    tight_samples.max_samples = 100;
    assert!(decode_audio_file_with(&wav_path, tight_samples).is_err());

    let mut tight_bytes = DecodeLimits::CLIP;
    tight_bytes.max_file_bytes = 64;
    assert!(decode_audio_file_with(&wav_path, tight_bytes).is_err());

    // Path traversal rejected.
    assert!(validate_safe_file_path(std::path::Path::new("../secret.wav"), "p").is_err());
    assert!(validate_safe_file_path(std::path::Path::new(""), "p").is_err());
    Ok(())
}

#[test]
fn deep_e2e_dsp_resample_identity_empty_upsample_downsample_and_custom_params() -> TestResult {
    assert!(resample_sinc_hann(&[], 16_000, 22_050)?.is_empty());

    let orig = synth_sine(16_000, 440.0, 0.25, 0.5);
    // Identity sample rate returns exact copy.
    assert_eq!(resample_sinc_hann(&orig, 16_000, 16_000)?, orig);

    // Upsample 16k -> 48k (3x) and downsample back to 16k preserves interior waveform.
    let up = resample_sinc_hann(&orig, 16_000, 48_000)?;
    assert_eq!(up.len(), orig.len() * 3);
    let back = resample_sinc_hann(&up, 48_000, 16_000)?;
    assert_eq!(back.len(), orig.len());
    // Exclude edge transients (first/last 64 samples).
    let (cos, _) =
        cosine_similarity_and_max_diff(&orig[64..orig.len() - 64], &back[64..back.len() - 64]);
    assert!(cos > 0.999, "roundtrip cosine too low: {cos}");

    // Custom filter params work and invalid params error.
    let custom = resample_sinc_hann_with_params(&orig, 16_000, 24_000, 12, 0.95)?;
    assert_eq!(custom.len(), orig.len() * 3 / 2);
    assert!(resample_sinc_hann_with_params(&orig, 16_000, 0, 6, 0.99).is_err());
    assert!(resample_sinc_hann_with_params(&orig, 16_000, 24_000, 0, 0.99).is_err());
    assert!(resample_sinc_hann_with_params(&orig, 16_000, 24_000, 6, 0.0).is_err());
    assert!(resample_sinc_hann_with_params(&orig, 16_000, 24_000, 6, 1.01).is_err());
    assert!(resample_sinc_hann_with_params(&orig, 16_000, 24_000, 6, f64::NAN).is_err());
    Ok(())
}

#[test]
fn deep_e2e_dsp_slaney_mel_basis_area_normalization_and_frequency_monotonicity() -> TestResult {
    let basis = slaney_mel_basis(22_050, 1024, 80, 0.0, 11_025.0);
    let n_freqs = 513;
    let mut prev_peak = 0usize;
    for m in 0..80 {
        let row = &basis[m * n_freqs..(m + 1) * n_freqs];
        let (peak_bin, peak_val) = row.iter().enumerate().fold(
            (0, 0.0_f32),
            |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            },
        );
        assert!(peak_val > 0.0, "mel filter {m} has zero peak");
        assert!(
            peak_bin >= prev_peak,
            "mel filter {m} peak {peak_bin} < prev {prev_peak}"
        );
        prev_peak = peak_bin;
    }

    // Boundary length: 385 samples succeeds (384 rejected).
    let min_mel = mel_spectrogram(&vec![0.0_f32; 385])?;
    assert_eq!(min_mel.num_mels, 80);
    assert_eq!(min_mel.num_frames, 1);
    let expected_floor = 1e-5_f32.ln();
    assert!(
        min_mel
            .data
            .iter()
            .all(|&v| (v - expected_floor).abs() < 1e-4)
    );
    Ok(())
}

#[test]
fn deep_e2e_dsp_kaldi_fbank_dc_removal_int16_scaling_and_frame_count_formula() -> TestResult {
    // Exact frame count boundary: 400 -> 1 frame, 559 -> 1 frame, 560 -> 2 frames.
    assert_eq!(kaldi_fbank(&vec![0.0_f32; 400], false)?.num_frames, 1);
    assert_eq!(kaldi_fbank(&vec![0.0_f32; 559], false)?.num_frames, 1);
    assert_eq!(kaldi_fbank(&vec![0.0_f32; 560], false)?.num_frames, 2);

    // Pure DC constant signal removes mean -> all zero -> log(f32::EPSILON) floor.
    let dc = vec![0.75_f32; 1_600];
    let dc_fb = kaldi_fbank(&dc, false)?;
    let floor_log = (f32::EPSILON as f64).ln() as f32;
    assert!(dc_fb.data.iter().all(|&v| (v - floor_log).abs() < 1e-4));

    // For a strong AC signal well above floor, `scale_int16=true` shifts log-power by +2*ln(32768).
    let tone = synth_sine(16_000, 1_000.0, 0.2, 0.4);
    let fb_unit = kaldi_fbank(&tone, false)?;
    let fb_i16 = kaldi_fbank(&tone, true)?;
    let expected_shift = 2.0 * (32_768.0_f32).ln();
    let max_unit = fb_unit
        .data
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let max_i16 = fb_i16
        .data
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        ((max_i16 - max_unit) - expected_shift).abs() < 1e-3,
        "shift={}, expected={expected_shift}",
        max_i16 - max_unit
    );
    Ok(())
}

#[test]
fn deep_e2e_dsp_w2v_features_odd_frame_truncation_and_campplus_shift_invariance() -> TestResult {
    // 720 samples -> 1 + (720 - 400) / 160 = 3 raw fbank frames (odd!).
    // w2v_features pads/stacks stride-2 pairs into 160-dim output with finite values.
    let short_tone = synth_sine(16_000, 500.0, 720.0 / 16_000.0, 0.3);
    assert_eq!(short_tone.len(), 720);
    let w2v = w2v_features(&short_tone)?;
    assert_eq!(w2v.feature_dim, 160);
    assert!(w2v.num_frames >= 1);
    assert_eq!(w2v.input_features.len(), w2v.num_frames * 160);
    assert_eq!(w2v.attention_mask.len(), w2v.num_frames);
    assert!(w2v.input_features.iter().all(|v| v.is_finite()));

    // CAMPPlus is invariant to global amplitude scaling of a broadband signal well above
    // FBANK_MEL_FLOOR, because log(k^2 * E) = log(E) + 2*ln(k) and utterance-mean subtraction
    // cancels the constant +2*ln(k) per Mel channel.
    let mut seed = 0x1234_5678_9abc_def0_u64;
    let sig_a: Vec<f32> = (0..8_000)
        .map(|i| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let noise = ((seed >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
            let low = (std::f32::consts::TAU * 60.0 * i as f32 / 16_000.0).sin();
            (noise + low) * 0.5
        })
        .collect();
    let sig_b: Vec<f32> = sig_a.iter().map(|&v| v * 3.0).collect();
    let cp_a = campplus_fbank(&sig_a)?;
    let cp_b = campplus_fbank(&sig_b)?;
    let (cos, max_diff) = cosine_similarity_and_max_diff(&cp_a.data, &cp_b.data);
    assert!(cos > 0.9999, "CAMPPlus scale invariance cos={cos}");
    assert!(
        max_diff < 1e-4,
        "CAMPPlus scale invariance max_diff={max_diff}"
    );
    Ok(())
}

#[test]
fn deep_e2e_dsp_cosine_similarity_and_max_diff_edge_cases() {
    let (c_eq, d_eq) = cosine_similarity_and_max_diff(&[1.0, -2.0, 3.0], &[1.0, -2.0, 3.0]);
    assert!((c_eq - 1.0).abs() < 1e-6 && d_eq == 0.0);

    let (c_opp, d_opp) = cosine_similarity_and_max_diff(&[1.0, -2.0], &[-1.0, 2.0]);
    assert!((c_opp + 1.0).abs() < 1e-6 && (d_opp - 4.0).abs() < 1e-6);

    let (c_orth, _) = cosine_similarity_and_max_diff(&[1.0, 0.0], &[0.0, 1.0]);
    assert!(c_orth.abs() < 1e-6);

    let (c_empty, d_empty) = cosine_similarity_and_max_diff(&[], &[]);
    assert_eq!(c_empty, 0.0);
    assert!(d_empty.is_infinite());

    let (c_mis, d_mis) = cosine_similarity_and_max_diff(&[1.0], &[1.0, 2.0]);
    assert_eq!(c_mis, 0.0);
    assert!(d_mis.is_infinite());
}

#[test]
fn deep_e2e_dsp_golden_ref_fixture_parity_check() -> TestResult {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("golden_ref.safetensors");
    if !fixture_path.is_file() {
        return Ok(());
    }
    let bytes = std::fs::read(&fixture_path)?;
    let st = SafeTensors::deserialize(&bytes)?;
    let extract_f32 = |name: &str| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let view = st.tensor(name)?;
        Ok(view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    };
    let audio_22k = extract_f32("audio_22k")?;
    let ref_mel = extract_f32("ref_mel")?;
    let mel = mel_spectrogram(&audio_22k)?;
    assert_eq!(mel.data.len(), ref_mel.len());
    let (cos_mel, _) = cosine_similarity_and_max_diff(&mel.data, &ref_mel);
    assert!(cos_mel > 0.9999, "golden ref_mel cos={cos_mel}");

    let audio_16k = extract_f32("audio_16k")?;
    let ref_cp = extract_f32("campplus_fbank")?;
    let cp = campplus_fbank(&audio_16k)?;
    assert_eq!(cp.data.len(), ref_cp.len());
    let (cos_cp, _) = cosine_similarity_and_max_diff(&cp.data, &ref_cp);
    assert!(cos_cp > 0.9999, "golden campplus_feat cos={cos_cp}");
    Ok(())
}

// ============================================================================
// Group D: Alignment, Viterbi Decoding, Phone Splitting & TextMap (6 tests)
// ============================================================================

#[test]
fn deep_e2e_align_decode_tokens_viterbi_pause_snapping_and_collapsed_sharing() {
    // 1.2s at 1kHz: leading silence 0..100ms, speech 100..400ms, pause 400..600ms,
    // speech 600..1000ms, trailing silence 1000..1200ms.
    let pcm: Vec<i16> = (0..1200)
        .map(|i| {
            if (100..400).contains(&i) || (600..1000).contains(&i) {
                12_000
            } else {
                0
            }
        })
        .collect();
    // 12 frames (100ms each) over 3 tokens: token 0 on 0..5, token 1 on 5..6 (inside silence!),
    // token 2 on 6..12.
    let mut values = vec![0.0_f32; 12 * 3];
    for t in 0..12 {
        let col = if t < 5 {
            0
        } else if t == 5 {
            1
        } else {
            2
        };
        values[t * 3 + col] = 1.0;
    }
    let decoded = decode_tokens(
        Attention {
            values: &values,
            frames: 12,
            columns: 3,
        },
        &[0, 1, 2],
        0.1,
        &[1.0; 12],
        &pcm,
        1_000,
    );
    assert_eq!(decoded.intervals.len(), 3);
    // Leading silence snapped off (>= 0.08s), trailing silence snapped off (<= 1.02s).
    assert!(
        decoded.intervals[0].start >= 0.08,
        "{:?}",
        decoded.intervals
    );
    assert!(decoded.intervals[2].end <= 1.02, "{:?}", decoded.intervals);
    // Monotone, non-overlapping, every token has positive duration after collapsed sharing.
    for iv in &decoded.intervals {
        assert!(iv.end > iv.start, "collapsed interval remained: {iv:?}");
    }
    for pair in decoded.intervals.windows(2) {
        assert!(
            pair[0].end <= pair[1].start + 1e-5,
            "{:?}",
            decoded.intervals
        );
    }
}

#[test]
fn deep_e2e_align_decode_tokens_fewer_frames_than_states_and_empty_inputs() {
    // Fewer frames (2) than states (4): unvisited states get shared intervals without panic.
    let values = [0.8_f32, 0.2, 0.0, 0.0, 0.1, 0.9, 0.0, 0.0];
    let pcm = vec![5_000_i16; 200];
    let decoded = decode_tokens(
        Attention {
            values: &values,
            frames: 2,
            columns: 4,
        },
        &[0, 1, 2, 3],
        0.1,
        &[],
        &pcm,
        1_000,
    );
    assert_eq!(decoded.intervals.len(), 4);
    assert_eq!(decoded.evidence.len(), 4);
    // Unattended trailing states have `attended == false`.
    assert!(!decoded.evidence[3].attended);

    // Sample rate 0 returns default empty output.
    let zero_sr = decode_tokens(
        Attention {
            values: &values,
            frames: 2,
            columns: 4,
        },
        &[0, 1],
        0.1,
        &[],
        &pcm,
        0,
    );
    assert!(zero_sr.intervals.is_empty());
}

#[test]
fn deep_e2e_align_segment_projects_normalized_tokens_onto_source_chars() {
    // Source "在2026年" -> normalized "在二零二六年".
    let seg = PreparedSegment {
        text: "<|zh|> 在二零二六年".to_owned(),
        tokens: vec![
            TokenSpan { id: 2, bytes: 0..6 },
            TokenSpan {
                id: 3,
                bytes: 7..10,
            }, // 在
            TokenSpan {
                id: 4,
                bytes: 10..22,
            }, // 二零二六
            TokenSpan {
                id: 5,
                bytes: 22..25,
            }, // 年
        ],
        prefix_len: 7,
        normalized_offset: 0,
    };
    let map = TextMap::new("在二零二六年", "在2026年");
    let cols = seg.tokens.len() + 2;
    let mut attn = vec![0.0_f32; 6 * cols];
    for (f, c) in [(0, 2), (1, 2), (2, 3), (3, 3), (4, 4), (5, 4)] {
        attn[f * cols + c] = 1.0;
    }
    let pcm = vec![9_000_i16; 16_000]; // 1.0 second
    let spans = align_segment(&seg, &map, &attn, 6, &pcm, 16_000);
    assert_eq!(spans.len(), 3);
    assert_eq!(spans[0].chars, 0..1); // 在
    assert_eq!(spans[1].chars, 1..5); // 2026
    assert_eq!(spans[2].chars, 5..6); // 年
    assert!(spans[0].start_secs >= 0.0 && spans[2].end_secs <= 1.01);
}

#[test]
fn deep_e2e_align_phones_split_syllable_zero_initials_uv_and_invalid_inputs() -> TestResult {
    let cases = [
        ("yi1", None, "i", 1),
        ("wu3", None, "u", 3),
        ("yu4", None, "v", 4),
        ("you3", None, "iu", 3),
        ("yue4", None, "ve", 4),
        ("yuan3", None, "van", 3),
        ("yun2", None, "vn", 2),
        ("wei4", None, "ui", 4),
        ("wen1", None, "un", 1),
        ("wang2", None, "uang", 2),
        ("xue3", Some("x"), "ve", 3),
        ("quan2", Some("q"), "van", 2),
        ("lü4", Some("l"), "v", 4),
        ("nu:3", Some("n"), "v", 3),
        ("de", Some("d"), "e", 5),
        ("zhuan1", Some("zh"), "uan", 1),
    ];
    for (raw, ini, fin, tone) in cases {
        let s = split_syllable(raw).ok_or_else(|| format!("failed to parse {raw}"))?;
        assert_eq!((s.initial, s.final_.as_str(), s.tone), (ini, fin, tone));
    }
    for bad in ["", "world", "sh", "123", "zh9", "ba0"] {
        assert!(split_syllable(bad).is_none(), "should reject {bad:?}");
    }
    Ok(())
}

#[test]
fn deep_e2e_align_phones_word_phones_cmudict_and_spelled_fallback_plus_split_phones() {
    // CMUdict lookup & OOV grapheme fallback (tch, igh, ph, silent trailing e).
    assert_eq!(word_phones("rust"), ["R", "AH", "S", "T"]);
    let oov = word_phones("phightche");
    assert!(oov.contains(&"F".to_owned()) && oov.contains(&"AY".to_owned()));

    // Full `split_phones` over Hanzi + English + pinyin override + ARPAbet override.
    let norm = "你 rust <|SPECIAL_TOKEN_2|>HANG2<|SPECIAL_TOKEN_2|> <|SPECIAL_TOKEN_1|>R EH1 \
                D<|SPECIAL_TOKEN_1|>";
    let src = "你 rust <行|hang2> <read|R EH1 D>";
    let map = TextMap::new(norm, src);
    let text = SpokenText {
        normalized: norm,
        body: 0..norm.len(),
        map: &map,
        source: src,
    };
    let hanzi_range = 0..3;
    let rust_range = 4..8;
    let py_start = norm.find("HANG2").unwrap_or(0);
    let arp_start = norm.find("R EH1 D").unwrap_or(0);
    let tokens = vec![
        (
            hanzi_range,
            Interval {
                start: 0.0,
                end: 0.3,
            },
        ),
        (
            rust_range,
            Interval {
                start: 0.3,
                end: 0.6,
            },
        ),
        (
            py_start..py_start + 5,
            Interval {
                start: 0.6,
                end: 0.9,
            },
        ),
        (
            arp_start..arp_start + 7,
            Interval {
                start: 0.9,
                end: 1.2,
            },
        ),
    ];
    // 1.2s voiced tone at 16kHz.
    let pcm = f32_to_pcm_i16(&synth_sine(16_000, 220.0, 1.2, 0.4));
    let phones = split_phones(&text, &tokens, &pcm, 16_000);
    // Expected: 你 (ini+fin=2) + rust (4) + HANG2 (ini+fin=2) + R EH D (3) = 11 phones.
    assert_eq!(phones.len(), 11, "{phones:?}");
    assert_eq!(phones[0].kind, PhoneKind::Initial);
    assert_eq!(phones[1].kind, PhoneKind::Final);
    assert!(phones[1].tone.is_some());
    assert!(phones.iter().all(|p| p.end >= p.start));
    assert!(phones.windows(2).all(|w| w[0].end <= w[1].start + 1e-4));
}

#[test]
fn deep_e2e_align_textmap_and_request_types_serialization() -> TestResult {
    assert_eq!(ALIGNER_NAME, "itts-attn");
    assert_eq!(ALIGNER_VERSION, 1);
    assert_eq!(MAX_ALIGN_CODES, 1_815);
    assert!((CODE_FRAME_SECS - 0.04).abs() < 1e-6);
    assert!((MIN_ALIGN_SECS - 0.1).abs() < 1e-6);

    assert_eq!(Conditioning::Recording.label(), "recording");
    assert_eq!(
        Conditioning::Speaker(SpeakerSource::VoiceId(VoiceId::new("v1")?)).label(),
        "voice"
    );

    let req = AlignmentRequest::builder()
        .recording(Recording::Pcm {
            samples: vec![0.0; 1600],
            sample_rate: 16_000,
        })
        .text(SynthesisText::new("测试对齐")?)
        .language(Language::Zh)
        .phones(true)
        .build();
    assert!(req.phones);
    assert_eq!(req.conditioning, Conditioning::Recording);

    let mut timing = SpanTiming::default();
    timing.chars = 0..2;
    timing.start_secs = 0.1;
    timing.end_secs = 0.5;
    let timing_json = serde_json::to_string(&timing)?;
    assert!(timing_json.contains("startSecs") && timing_json.contains("endSecs"));
    assert_eq!(serde_json::from_str::<SpanTiming>(&timing_json)?, timing);

    let mut qual = AlignmentQuality::default();
    qual.confidence = 0.9;
    qual.coverage = 1.0;
    qual.weak = vec![2..3, 5..7];
    let qual_json = serde_json::to_string(&qual)?;
    assert_eq!(serde_json::from_str::<AlignmentQuality>(&qual_json)?, qual);

    let mut out = AlignmentOutput::default();
    out.spans = vec![timing];
    out.quality = qual;
    out.duration_secs = 1.0;
    out.codes = 25;
    out.timings = AlignmentTimings::default();
    assert_eq!(out.codes, 25);
    Ok(())
}

// ============================================================================
// Group E: `EmoMatrix`, `SpeakerContext`, `SpkProjWeights`, Loader & Configs (7 tests)
// ============================================================================

#[test]
fn deep_e2e_emo_matrix_prototype_cosine_selection_exactness() -> TestResult {
    // Construct a 73x192 spk_matrix where each row `r` is unit vector `e_{r % 192}`,
    // and emo_matrix row `r` has constant value `(r + 1) as f32`.
    let mut spk = vec![0.0_f32; EMO_PROTOTYPE_ROWS * STYLE_DIM];
    let mut emo = vec![0.0_f32; EMO_PROTOTYPE_ROWS * CONDS_DIM];
    for r in 0..EMO_PROTOTYPE_ROWS {
        spk[r * STYLE_DIM + r] = 1.0;
        for c in 0..CONDS_DIM {
            emo[r * CONDS_DIM + c] = (r + 1) as f32;
        }
    }
    let spk_bytes: Vec<u8> = spk.iter().flat_map(|v| v.to_le_bytes()).collect();
    let emo_bytes: Vec<u8> = emo.iter().flat_map(|v| v.to_le_bytes()).collect();
    let st_bytes = safetensors::serialize(
        vec![
            (
                "spk_matrix",
                TensorView::new(Dtype::F32, vec![EMO_PROTOTYPE_ROWS, STYLE_DIM], &spk_bytes)?,
            ),
            (
                "emo_matrix",
                TensorView::new(Dtype::F32, vec![EMO_PROTOTYPE_ROWS, CONDS_DIM], &emo_bytes)?,
            ),
        ],
        None,
    )?;
    let matrix = EmoMatrix::from_safetensors_bytes(&st_bytes)?;

    // Category 0 covers rows 0..3; pick row 2. Category 1 covers rows 3..20; pick row 10.
    let mut style = vec![0.0_f32; STYLE_DIM];
    style[2] = 0.9;
    style[10] = 0.8;
    assert_eq!(
        EMO_PROTOTYPE_COUNTS.iter().sum::<usize>(),
        EMO_PROTOTYPE_ROWS
    );
    let weights = [0.5_f32, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let selected = matrix.select_emotion_vector(&style, &weights)?;
    // Expected every element = 0.5 * (2 + 1) + 0.25 * (10 + 1) = 1.5 + 2.75 = 4.25.
    assert_eq!(selected.len(), CONDS_DIM);
    assert!(selected.iter().all(|&v| (v - 4.25).abs() < 1e-5));
    Ok(())
}

#[test]
fn deep_e2e_emo_matrix_load_or_embedded_override_and_corrupt_override_rejection() -> TestResult {
    let emb = EmoMatrix::embedded()?;
    assert_eq!(EmoMatrix::load_or_embedded(None)?, emb);

    let dir = tempfile::tempdir()?;
    // Empty dir falls back to embedded matrix.
    assert_eq!(EmoMatrix::load_or_embedded(Some(dir.path()))?, emb);

    // Corrupt override file on disk must error instead of silently falling back.
    std::fs::write(dir.path().join("emo_matrix.safetensors"), b"corrupt")?;
    assert!(EmoMatrix::load_or_embedded(Some(dir.path())).is_err());
    Ok(())
}

#[test]
fn deep_e2e_speaker_context_golden_fixture_and_missing_metadata_or_dtype_guards() -> TestResult {
    let golden_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("golden_speaker.itts_voice");
    if golden_path.is_file() {
        let ctx = SpeakerContext::load_from_path(&golden_path)?;
        let bytes = ctx.to_safetensors_bytes()?;
        let reloaded = SpeakerContext::from_safetensors_bytes(&bytes)?;
        assert_eq!(ctx, reloaded);
        assert!(ctx.style.iter().all(|v| v.is_finite()));
    }

    // Reject missing metadata / wrong dtype (F16 instead of F32) / missing `style`.
    let conds_b = vec![0u8; CONDS_FRAMES * CONDS_DIM * 4];
    let prompt_b = vec![0u8; 4 * PROMPT_CONDITION_DIM * 4];
    let mel_b = vec![0u8; REF_MEL_BINS * 4 * 4];
    let style_f16 = vec![0u8; STYLE_DIM * 2];
    let meta = HashMap::from([
        ("format_version".to_owned(), "1".to_owned()),
        ("model_id".to_owned(), "test".to_owned()),
        ("source_audio_blake3".to_owned(), "0".repeat(64)),
        ("emo_alpha".to_owned(), "1.0".to_owned()),
    ]);

    let wrong_dtype = safetensors::serialize(
        vec![
            (
                "conds",
                TensorView::new(Dtype::F32, vec![1, CONDS_FRAMES, CONDS_DIM], &conds_b)?,
            ),
            (
                "prompt_condition",
                TensorView::new(Dtype::F32, vec![1, 4, PROMPT_CONDITION_DIM], &prompt_b)?,
            ),
            (
                "ref_mel",
                TensorView::new(Dtype::F32, vec![1, REF_MEL_BINS, 4], &mel_b)?,
            ),
            (
                "style",
                TensorView::new(Dtype::F16, vec![1, STYLE_DIM], &style_f16)?,
            ),
        ],
        Some(meta.clone()),
    )?;
    assert!(SpeakerContext::from_safetensors_bytes(&wrong_dtype).is_err());

    let missing_style = safetensors::serialize(
        vec![
            (
                "conds",
                TensorView::new(Dtype::F32, vec![1, CONDS_FRAMES, CONDS_DIM], &conds_b)?,
            ),
            (
                "prompt_condition",
                TensorView::new(Dtype::F32, vec![1, 4, PROMPT_CONDITION_DIM], &prompt_b)?,
            ),
            (
                "ref_mel",
                TensorView::new(Dtype::F32, vec![1, REF_MEL_BINS, 4], &mel_b)?,
            ),
        ],
        Some(meta),
    )?;
    assert!(SpeakerContext::from_safetensors_bytes(&missing_style).is_err());
    Ok(())
}

#[test]
fn deep_e2e_spk_proj_weights_npz_valid_and_corrupt_guards() -> TestResult {
    let mut weight = vec![0.0_f32; 1280 * 192];
    for r in 0..1280 {
        weight[r * 192 + (r % 192)] = 2.0;
    }
    let bias: Vec<f32> = (0..1280).map(|i| i as f32 * 0.01).collect();
    let w_npy = make_npy_f32(&[1280, 192], &weight);
    let b_npy = make_npy_f32(&[1280], &bias);
    let npz = make_stored_zip(&[("weight.npy", &w_npy), ("bias.npy", &b_npy)]);

    let proj = SpkProjWeights::from_npz_bytes(&npz)?;
    let style: Vec<f32> = (0..192).map(|i| i as f32 * 0.5).collect();
    let out = proj.project(&style)?;
    assert_eq!(out.len(), 1280);
    for r in 0..1280 {
        let expected = 2.0 * style[r % 192] + bias[r];
        assert!((out[r] - expected).abs() < 1e-4);
    }

    // Wrong style length rejected.
    assert!(proj.project(&[0.0; 10]).is_err());
    // Corrupt ZIP, missing bias.npy, wrong weight shape all rejected.
    assert!(SpkProjWeights::from_npz_bytes(b"not a zip").is_err());
    let missing_bias = make_stored_zip(&[("weight.npy", &w_npy)]);
    assert!(SpkProjWeights::from_npz_bytes(&missing_bias).is_err());
    let bad_w = make_npy_f32(&[10, 192], &vec![0.0; 1920]);
    let bad_shape_npz = make_stored_zip(&[("weight.npy", &bad_w), ("bias.npy", &b_npy)]);
    assert!(SpkProjWeights::from_npz_bytes(&bad_shape_npz).is_err());
    Ok(())
}

#[test]
fn deep_e2e_safetensors_loader_dead_weight_filtering_and_dedup() -> TestResult {
    // 1. SemanticModel: layer 16 kept, layer 17 + masked_spec_embed skipped, _mean/_std in buffers.
    let v4 = [1.0_f32, 2.0, 3.0, 4.0];
    let b4: Vec<u8> = v4.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sem_bytes = safetensors::serialize(
        vec![
            (
                "encoder.layers.16.final_layer_norm.weight",
                TensorView::new(Dtype::F32, vec![4], &b4)?,
            ),
            (
                "encoder.layers.17.final_layer_norm.weight",
                TensorView::new(Dtype::F32, vec![4], &b4)?,
            ),
            (
                "masked_spec_embed",
                TensorView::new(Dtype::F32, vec![4], &b4)?,
            ),
            ("_mean", TensorView::new(Dtype::F32, vec![4], &b4)?),
            ("_std", TensorView::new(Dtype::F32, vec![4], &b4)?),
        ],
        None,
    )?;
    let sem_loaded =
        SafeTensorsLoader::load_from_bytes(ModelWeightKind::SemanticModel, &sem_bytes)?;
    assert_eq!(sem_loaded.skipped_count, 2);
    assert_eq!(sem_loaded.skipped_bytes, 32);
    assert!(sem_loaded.buffers.contains_key("_mean"));
    assert!(sem_loaded.buffers.contains_key("_std"));
    assert!(
        sem_loaded
            .tensors
            .contains_key("encoder.layers.16.final_layer_norm.weight")
    );

    // 2. SemanticCodec vs SemanticCodecEncoder partition keys cleanly.
    assert!(!SafeTensorsLoader::should_keep_tensor(
        ModelWeightKind::SemanticCodec,
        "encoder.blocks.0.weight"
    ));
    assert!(SafeTensorsLoader::should_keep_tensor(
        ModelWeightKind::SemanticCodecEncoder,
        "encoder.blocks.0.weight"
    ));
    assert!(SafeTensorsLoader::should_keep_tensor(
        ModelWeightKind::SemanticCodecEncoder,
        "quantizer.quantizers.0.codebook.weight"
    ));
    assert!(!SafeTensorsLoader::should_keep_tensor(
        ModelWeightKind::LengthRegulator,
        "embedding.weight"
    ));
    assert!(!SafeTensorsLoader::should_keep_tensor(
        ModelWeightKind::CampPlus,
        "head.bn.num_batches_tracked"
    ));

    // 3. BigVGAN deduplicates duplicate Kaiser-Sinc filters into `_kaiser_sinc_filter`.
    let bv_bytes = safetensors::serialize(
        vec![
            (
                "act.0.upsample.filter",
                TensorView::new(Dtype::F32, vec![4], &b4)?,
            ),
            (
                "act.0.lowpass.filter",
                TensorView::new(Dtype::F32, vec![4], &b4)?,
            ),
            (
                "act.1.upsample.filter",
                TensorView::new(Dtype::F32, vec![4], &b4)?,
            ),
        ],
        None,
    )?;
    let bv_loaded = SafeTensorsLoader::load_from_bytes(ModelWeightKind::BigVgan, &bv_bytes)?;
    assert_eq!(bv_loaded.skipped_count, 2);
    assert!(bv_loaded.buffers.contains_key("_kaiser_sinc_filter"));
    assert_eq!(bv_loaded.buffers["_kaiser_sinc_filter"].as_f32()?, &v4);
    Ok(())
}

#[test]
fn deep_e2e_engine_config_yaml_default_file_and_cross_field_validation() -> TestResult {
    let default_yaml = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("config/default.yaml");
    let cfg = EngineConfig::from_yaml_file(&default_yaml)?;
    assert_eq!(cfg.sample_rate, SampleRate::Native);
    assert_eq!(cfg.text_pos_capacity, 602);
    cfg.validate_config()?;

    // Cross-field invariant: max_text_tokens_per_segment + 2 <= text_pos_capacity.
    assert!(
        EngineConfig::from_yaml_str("text_pos_capacity: 20\nmax_text_tokens_per_segment: 19\n")
            .is_err()
    );
    assert!(
        EngineConfig::from_yaml_str("text_pos_capacity: 20\nmax_text_tokens_per_segment: 18\n")
            .is_ok()
    );

    // Oversized YAML (>64 KiB) rejected.
    let huge = format!("# {}\n", "a".repeat(66_000));
    assert!(EngineConfig::from_yaml_str(&huge).is_err());

    // Unsafe traversal paths in config fields rejected.
    assert!(EngineConfig::from_yaml_str("model_dir: ../escape\n").is_err());
    assert!(EngineConfig::from_yaml_str("voices_dir: ../escape\n").is_err());
    assert!(EngineConfig::from_yaml_str("glossary_path: ../escape.yaml\n").is_err());

    // Nested sampling/cfm range errors caught.
    assert!(EngineConfig::from_yaml_str("cfm:\n  n_timesteps: 0\n").is_err());
    assert!(EngineConfig::from_yaml_str("cfm:\n  n_timesteps: 101\n").is_err());
    assert!(EngineConfig::from_yaml_str("sampling:\n  max_mel_tokens: 0\n").is_err());
    assert!(EngineConfig::from_yaml_str("sampling:\n  max_mel_tokens: 1816\n").is_err());
    Ok(())
}

#[test]
fn deep_e2e_speech_context_synthesis_request_and_voice_extract_request_serde() -> TestResult {
    let req = SynthesisRequest::builder()
        .text(SynthesisText::new("续写测试。")?)
        .speaker(SpeakerSource::VoiceId(VoiceId::new("spk_1")?))
        .language(Language::ZhEn)
        .sampling(
            SamplingParams::builder()
                .seed(Some(99))
                .greedy(false)
                .build(),
        )
        .cfm(
            CfmParams::builder()
                .duration_factor(DurationFactor::new(0.9)?)
                .n_timesteps(15)
                .cfg_rate(CfgRate::new(0.8)?)
                .build(),
        )
        .emo_alpha(EmoAlpha::new(0.75)?)
        .emo_vector(Some(EmotionVector::new([
            0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2,
        ])?))
        .align(true)
        .sample_rate(SampleRate::Hifi)
        .context(SpeechContext::Spoken {
            token_ids: vec![58839, 100, 200],
            codes: vec![12, 34, 56],
        })
        .continuity(true)
        .build();
    let json = serde_json::to_string(&req)?;
    assert_eq!(serde_json::from_str::<SynthesisRequest>(&json)?, req);

    let ext = VoiceExtractRequest::builder()
        .voice_id(VoiceId::new("cloned_1")?)
        .ref_audio_path(PathBuf::from("/tmp/ref.wav"))
        .emo_alpha(EmoAlpha::new(0.9)?)
        .build();
    let ext_json = serde_json::to_string(&ext)?;
    assert_eq!(serde_json::from_str::<VoiceExtractRequest>(&ext_json)?, ext);

    // `resolve_model_dir` rejects missing explicit directory and traversal path.
    let dir = tempfile::tempdir()?;
    assert!(resolve_model_dir(Some(dir.path()), "").is_err());
    assert!(resolve_model_dir(Some(std::path::Path::new("../nope")), "").is_err());
    Ok(())
}

// ============================================================================
// Group F: Sampler, Regulator & VoiceStore Deep Invariants (5 tests)
// ============================================================================

#[test]
fn deep_e2e_sampler_top_p_nucleus_cutoff_and_always_keeps_top1() -> TestResult {
    let seen = SeenTokenBitSet::empty();
    let mut rng = SamplerRng::new(2026);

    // Logits for probabilities ~[0.5, 0.3, 0.2]
    let base_logits = [0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln()];

    // Tiny top_p = 0.01 must STILL keep the top-1 token (index 0) 100% of the time.
    let p_tiny = SamplingParams::builder()
        .greedy(false)
        .top_k(TopK::new(0)?)
        .top_p(TopP::new(0.01)?)
        .temperature(Temperature::new(1.0)?)
        .repetition_penalty(RepetitionPenalty::new(1.0)?)
        .build();
    for _ in 0..40 {
        let mut l = base_logits;
        assert_eq!(sample_next_token(&mut l, &seen, &p_tiny, &mut rng)?, 0);
    }

    // top_p = 0.55 includes idx 0 (cum 0.5) and idx 1 (cum 0.8 > 0.55), excludes idx 2.
    let p_mid = SamplingParams::builder()
        .greedy(false)
        .top_k(TopK::new(0)?)
        .top_p(TopP::new(0.55)?)
        .temperature(Temperature::new(1.0)?)
        .repetition_penalty(RepetitionPenalty::new(1.0)?)
        .build();
    let mut saw_0 = false;
    let mut saw_1 = false;
    for _ in 0..120 {
        let mut l = base_logits;
        let tok = sample_next_token(&mut l, &seen, &p_mid, &mut rng)?;
        assert!(tok == 0 || tok == 1, "token {tok} escaped top_p=0.55");
        saw_0 |= tok == 0;
        saw_1 |= tok == 1;
    }
    assert!(saw_0 && saw_1, "expected both nucleus tokens to be sampled");
    Ok(())
}

#[test]
fn deep_e2e_sampler_temperature_sharpness_and_top_k_zero_unbounded() -> TestResult {
    let seen = SeenTokenBitSet::empty();
    let mut rng = SamplerRng::new(77);

    // Low temperature (0.05) sharpens [1.0, 0.5, 0.0, -0.5] heavily onto index 0.
    let cold = SamplingParams::builder()
        .greedy(false)
        .top_k(TopK::new(0)?)
        .top_p(TopP::new(1.0)?)
        .temperature(Temperature::new(0.05)?)
        .repetition_penalty(RepetitionPenalty::new(1.0)?)
        .build();
    let mut hits_zero_cold = 0usize;
    for _ in 0..80 {
        let mut l = [1.0_f32, 0.5, 0.0, -0.5];
        if sample_next_token(&mut l, &seen, &cold, &mut rng)? == 0 {
            hits_zero_cold += 1;
        }
    }
    assert_eq!(hits_zero_cold, 80);

    // High temperature (2.0) with top_k=0 spreads draws across all 4 tokens.
    let hot = SamplingParams::builder()
        .greedy(false)
        .top_k(TopK::new(0)?)
        .top_p(TopP::new(1.0)?)
        .temperature(Temperature::new(2.0)?)
        .repetition_penalty(RepetitionPenalty::new(1.0)?)
        .build();
    let mut counts = [0usize; 4];
    for _ in 0..200 {
        let mut l = [1.0_f32, 0.5, 0.0, -0.5];
        let tok = sample_next_token(&mut l, &seen, &hot, &mut rng)? as usize;
        counts[tok] += 1;
    }
    assert!(
        counts.iter().all(|&c| c > 0),
        "hot sampling counts: {counts:?}"
    );
    Ok(())
}

#[test]
fn deep_e2e_sampler_nan_and_inf_logits_resilience() -> TestResult {
    let seen = SeenTokenBitSet::empty();
    let mut rng = SamplerRng::new(9);
    let params = SamplingParams::builder().greedy(false).build();
    let greedy = SamplingParams::builder().greedy(true).build();

    // Mixed NaN + finite selects finite winner.
    let mut mixed = [f32::NAN, f32::NEG_INFINITY, 3.0, f32::NAN];
    assert_eq!(sample_next_token(&mut mixed, &seen, &greedy, &mut rng)?, 2);

    let mut mixed_s = [f32::NAN, f32::NEG_INFINITY, 3.0, f32::NAN];
    assert_eq!(
        sample_next_token(&mut mixed_s, &seen, &params, &mut rng)?,
        2
    );

    // All -inf or all NaN never panics and returns a valid index.
    let mut all_ninf = [f32::NEG_INFINITY; 5];
    let idx = sample_next_token(&mut all_ninf, &seen, &params, &mut rng)?;
    assert!((0..5).contains(&idx));
    let mut all_nan = [f32::NAN; 5];
    let idx2 = sample_next_token(&mut all_nan, &seen, &params, &mut rng)?;
    assert!((0..5).contains(&idx2));
    Ok(())
}

#[test]
fn deep_e2e_seen_token_bitset_boundaries_and_penalty_one_noop() {
    let mut set = SeenTokenBitSet::empty();
    for tid in [0usize, 63, 64, 127, 8192, 8193, 8255] {
        set.insert(tid);
        assert!(set.contains(tid), "missing bit {tid}");
    }
    // Out-of-bounds insertions are safely ignored.
    set.insert(8256);
    set.insert(100_000);
    assert!(!set.contains(8256));
    assert!(!set.contains(100_000));

    // Penalty == 1.0 is an exact no-op.
    let orig = vec![-2.5_f32, 0.0, 4.0, 8.0];
    let mut logits = orig.clone();
    set.apply_repetition_penalty(&mut logits, 1.0);
    assert_eq!(logits, orig);

    // Zero stays zero under penalty > 1.0.
    let mut zero_set = SeenTokenBitSet::empty();
    zero_set.insert(1);
    zero_set.apply_repetition_penalty(&mut logits, 4.0);
    assert_eq!(logits[1], 0.0);
}

#[test]
fn deep_e2e_nearest_expand_indices_prime_ratios_and_corrupt_voice_store_file() -> TestResult {
    // Prime upsample 7 -> 19 and downsample 19 -> 7.
    let up = nearest_expand_indices(7, 19);
    assert_eq!(up.len(), 19);
    assert_eq!(up.first(), Some(&0));
    assert_eq!(up.last(), Some(&6));
    assert!(up.windows(2).all(|w| w[0] <= w[1]));

    let down = nearest_expand_indices(19, 7);
    assert_eq!(down.len(), 7);
    assert!(down.windows(2).all(|w| w[0] <= w[1]));
    assert!(down.iter().all(|&i| (0..19).contains(&i)));

    // 1 -> 13 maps every output frame to 0.
    assert_eq!(nearest_expand_indices(1, 13), vec![0; 13]);
    assert_eq!(nearest_expand_indices(13, 1), vec![0]);

    // VoiceStore rejects corrupted `.itts_voice` file on disk cleanly.
    let dir = tempfile::tempdir()?;
    let voices = dir.path().join("voices");
    std::fs::create_dir_all(&voices)?;
    std::fs::write(voices.join("broken.itts_voice"), b"not a safetensors file")?;
    let store = VoiceStore::new(&voices)?;
    assert!(store.get(&VoiceId::new("broken")?).is_err());
    Ok(())
}

// ============================================================================
// Group G: macOS Metal Core Model Helpers (2 tests, cleanly cfg-gated)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use tensa_index_tts::core::models::{
        CAMP_SEG_LEN, CFM_HEAD_DIM, CoreMetal, Tensor, compute_rope_freqs, seg_pool_100,
    };

    use super::TestResult;

    #[test]
    fn deep_e2e_cfm_compute_rope_freqs_shape_unit_norm_and_zero_seq_error() -> TestResult {
        assert!(compute_rope_freqs(0).is_err());

        let seq_len = 19usize;
        let table = compute_rope_freqs(seq_len)?;
        assert_eq!(table.shape(), &[seq_len, CFM_HEAD_DIM / 2, 2]);
        let vals = table.to_f32_vec()?;
        // Position 0: cos(0)=1, sin(0)=0 for every frequency pair.
        for k in 0..(CFM_HEAD_DIM / 2) {
            assert!((vals[2 * k] - 1.0).abs() < 1e-6);
            assert!(vals[2 * k + 1].abs() < 1e-6);
        }
        // Every (cos, sin) pair satisfies cos^2 + sin^2 == 1.
        for pair in vals.as_chunks::<2>().0 {
            let norm_sq = pair[0] * pair[0] + pair[1] * pair[1];
            assert!((norm_sq - 1.0).abs() < 1e-5, "non-unit RoPE pair: {pair:?}");
        }
        Ok(())
    }

    #[test]
    fn deep_e2e_campplus_seg_pool_100_partial_tail_segment_and_rank_guard() -> TestResult {
        let rt = CoreMetal::shared()?;
        // Rank != 3 rejected.
        let bad_2d = Tensor::from_f32_slice(&rt, &[1.0_f32; 12], &[3, 4])?;
        assert!(seg_pool_100(&bad_2d).is_err());

        // T = 137 (> CAMP_SEG_LEN=100) has one full 100-frame segment + one 37-frame tail segment.
        let (b, t, c) = (2usize, CAMP_SEG_LEN + 37, 5usize);
        let data: Vec<f32> = (0..(b * t * c))
            .map(|i| {
                let ti = (i / c) % t;
                if ti < CAMP_SEG_LEN { 2.0 } else { 8.0 }
            })
            .collect();
        let inp = Tensor::from_f32_slice(&rt, &data, &[b, t, c])?;
        let pooled = seg_pool_100(&inp)?;
        assert_eq!(pooled.shape(), &[b, t, c]);
        let got = pooled.to_f32_vec()?;
        for bi in 0..b {
            for ti in 0..t {
                let expected = if ti < CAMP_SEG_LEN { 2.0 } else { 8.0 };
                for ci in 0..c {
                    let v = got[(bi * t + ti) * c + ci];
                    assert!((v - expected).abs() < 1e-5, "b={bi} t={ti} c={ci} got={v}");
                }
            }
        }
        Ok(())
    }
}
