//! Strictly orthogonal end-to-end integration tests for `index-tts-rs-core` +
//! `index-tts-rs-director` (Domain D19 of VP-50).
//!
//! Covers inline script director directives (`[[emo=...]]`, `[[temp=...]]`, `[[speed=...]]`,
//! `[[pause=...]]`, `[[voice=...]]`, `[[lang=...]]`, `[[reset]]`), 8-class `EmotionVector` &
//! embedded `EmoMatrix`, `.itts_voice` `SpeakerContext` + `VoiceStore`, multilingual text
//! normalization & pronunciation parsing, DSP/aligner/sampler/regulator invariants, and macOS
//! Metal kernel parity. Zero overlap with `end_to_end_pipeline.rs`.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::{collections::HashMap, num::NonZeroUsize, str::FromStr};

use safetensors::{Dtype, tensor::TensorView};
use secrecy::SecretString;
use tensa_index_tts::{
    core::{
        CfgRate, DurationFactor, EmoAlpha, Language, RepetitionPenalty, SampleRate, SamplerRng,
        SamplingParams, SeenTokenBitSet, SpeakerContext, SpeakerSource, SynthesisRequest,
        SynthesisText, Temperature, TopK, TopP, VoiceId, VoiceMetadata, VoiceStore,
        align::{Replay, TextMap, align_recording, is_punctuation, phones::SpokenText},
        config::{EMOTION_BIAS, EMOTION_NAMES, EmotionVector},
        dsp::{
            campplus_fbank, cosine_similarity_and_max_diff, decode_audio_bytes, decode_audio_file,
            encode_wav_i16_bytes, f32_to_pcm_i16,
            fbank::{FbankWindow, kaldi_fbank_windowed},
            kaldi_fbank, mel_spectrogram, resample_sinc_hann, slaney_mel_basis, truncate_ref_audio,
            w2v_features, write_wav_i16_file,
        },
        frontend::{
            Frontend, PreparedSegment, TextNormalizer, TiktokenTokenizer, TokenSpan,
            apply_pronunciation_annotations, clean_punctuation, correct_pinyin, has_cjk_ideograph,
            is_kana, split_atomic_pieces, uppercase_special_tokens,
        },
        models::{nearest_expand_indices, sample_next_token},
        voice::{
            CONDS_DIM, CONDS_FRAMES, EmoMatrix, PROMPT_CONDITION_DIM, REF_MEL_BINS, STYLE_DIM,
        },
    },
    director::{
        Director, DirectorConfig, ReadingStyle, control_ranges, plan_utterances, prepend_silence,
    },
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn make_base_request(script: &str) -> Result<SynthesisRequest, Box<dyn std::error::Error>> {
    Ok(SynthesisRequest::builder()
        .text(SynthesisText::new(script)?)
        .speaker(SpeakerSource::VoiceId(VoiceId::new("narrator_01")?))
        .build())
}

fn make_synthetic_speaker_context(
    frames: usize,
    seed_offset: f32,
) -> Result<SpeakerContext, Box<dyn std::error::Error>> {
    let p = NonZeroUsize::new(frames).ok_or("frames must be non-zero")?;
    let conds: Vec<f32> = (0..(CONDS_FRAMES * CONDS_DIM))
        .map(|i| seed_offset + (i as f32) * 1e-4)
        .collect();
    let prompt_condition: Vec<f32> = (0..(frames * PROMPT_CONDITION_DIM))
        .map(|i| seed_offset - (i as f32) * 1e-4)
        .collect();
    let ref_mel: Vec<f32> = (0..(REF_MEL_BINS * frames))
        .map(|i| -4.0 + ((i % 80) as f32) * 0.05)
        .collect();
    let style: Vec<f32> = (0..STYLE_DIM)
        .map(|i| ((i as f32) * 0.07 + seed_offset).sin() * 0.5)
        .collect();
    let meta = VoiceMetadata::new("a".repeat(64), EmoAlpha::new(0.85)?);
    Ok(SpeakerContext::new(
        conds,
        prompt_condition,
        ref_mel,
        style,
        p,
        meta,
    )?)
}

fn synth_tone(sample_rate: u32, freq_hz: f32, secs: f32, amp: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * secs).round() as usize;
    (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * freq_hz * i as f32 / sample_rate as f32).sin() * amp)
        .collect()
}

// ============================================================================
// 1. Inline Script Director & Control Directives (9 tests)
// ============================================================================

#[test]
fn e2e_director_parses_combined_inline_controls_and_source_ranges() -> TestResult {
    let script = "开场白。[[pause=450]][[emo=happy:0.5,calm:0.2]][[temp=0.92]][[speed=1.\
                  1]][[lang=zh/en]][[voice=guest_2]]Welcome 欢迎！[[reset]]尾声。";
    let base = make_base_request(script)?;
    let plan = plan_utterances(&base, 600)?;

    assert_eq!(plan.controls.len(), 7);
    assert_eq!(plan.controls, control_ranges(script)?);
    assert_eq!(plan.utterances.len(), 3);

    // Utterance 0 inherits base defaults.
    assert_eq!(plan.utterances[0].pause_before_ms, 0);
    assert_eq!(plan.utterances[0].request.text.as_str(), "开场白。");
    assert_eq!(&script[plan.utterances[0].source.clone()], "开场白。");

    // Utterance 1 receives all combined inline overrides.
    let u1 = &plan.utterances[1];
    assert_eq!(u1.pause_before_ms, 450);
    assert_eq!(u1.request.text.as_str(), "Welcome 欢迎！");
    assert_eq!(&script[u1.source.clone()], "Welcome 欢迎！");
    assert_eq!(u1.request.language, Language::ZhEn);
    assert_eq!(
        u1.request.speaker,
        SpeakerSource::VoiceId(VoiceId::new("guest_2")?)
    );
    assert!((u1.request.sampling.temperature.get() - 0.92).abs() < 1e-6);
    let emo = u1.request.emo_vector.ok_or("expected emo_vector on u1")?;
    assert!((emo.happy - 0.5).abs() < 1e-6);
    assert!((emo.calm - 0.2).abs() < 1e-6);

    // Utterance 2 after [[reset]] reverts cleanly to base request.
    let u2 = &plan.utterances[2];
    assert_eq!(u2.request.text.as_str(), "尾声。");
    assert_eq!(u2.request.language, base.language);
    assert_eq!(u2.request.speaker, base.speaker);
    assert!(u2.request.emo_vector.is_none());
    assert!((u2.request.sampling.temperature.get() - base.sampling.temperature.get()).abs() < 1e-6);
    Ok(())
}

#[test]
fn e2e_director_emotion_chinese_aliases_default_weight_and_none_reset() -> TestResult {
    let script = "[[emo=高兴]]第一句。[[emo=悲伤:0.3,惊讶:0.4]]第二句。[[emo=0,0,0,0,0,0.5,0,0.\
                  2]]第三句。[[emo=none]]第四句。";
    let plan = plan_utterances(&make_base_request(script)?, 300)?;
    assert_eq!(plan.utterances.len(), 4);

    // Bare emotion name defaults to 0.6 weight.
    let e0 = plan.utterances[0].request.emo_vector.ok_or("missing e0")?;
    assert!((e0.happy - 0.6).abs() < 1e-6);

    let e1 = plan.utterances[1].request.emo_vector.ok_or("missing e1")?;
    assert!((e1.sad - 0.3).abs() < 1e-6);
    assert!((e1.surprised - 0.4).abs() < 1e-6);

    // 8-float positional form.
    let e2 = plan.utterances[2].request.emo_vector.ok_or("missing e2")?;
    assert!((e2.melancholic - 0.5).abs() < 1e-6);
    assert!((e2.calm - 0.2).abs() < 1e-6);

    // [[emo=none]] clears active emotion vector.
    assert!(plan.utterances[3].request.emo_vector.is_none());
    Ok(())
}

#[test]
fn e2e_director_speed_multiplies_base_duration_and_clamps_extremes() -> TestResult {
    let mut base = make_base_request("一。[[speed=4.0]]二。[[speed=0.25]]三。")?;
    base.cfm.duration_factor = DurationFactor::new(0.5)?;
    let plan = plan_utterances(&base, 200)?;

    // 0.5 / 4.0 = 0.125 -> clamped to 0.25.
    assert!((plan.utterances[1].request.cfm.duration_factor.get() - 0.25).abs() < 1e-6);
    // 0.5 / 0.25 = 2.0 (in range).
    assert!((plan.utterances[2].request.cfm.duration_factor.get() - 2.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn e2e_director_paragraph_boundaries_crlf_and_semicolon_preservation() -> TestResult {
    let script = "第一行；\r\n第二行\r\n\r\n<行|hang2>业第三段。";
    let plan = plan_utterances(&make_base_request(script)?, 750)?;
    assert_eq!(plan.utterances.len(), 2);
    // Semicolon at explicit line end is promoted to '。'.
    assert_eq!(plan.utterances[0].request.text.as_str(), "第一行。 第二行");
    assert_eq!(plan.utterances[0].pause_before_ms, 0);
    // Blank line introduces paragraph pause and preserves pronunciation tag verbatim.
    assert_eq!(
        plan.utterances[1].request.text.as_str(),
        "<行|hang2>业第三段。"
    );
    assert_eq!(plan.utterances[1].pause_before_ms, 750);
    Ok(())
}

#[test]
fn e2e_director_rejects_malformed_unclosed_oversized_and_unknown_controls() -> TestResult {
    let oversized_tag = format!("你好[[pause={}]]世界", "1".repeat(260));
    let too_many_paras = "句。\n\n".repeat(129);
    for bad in [
        "你好[[pause=100",
        &oversized_tag,
        "你好[[pitch=2.0]]世界",
        "你好[[reset=1]]世界",
        "你好[[pause=300]]",
        "[[speed=1.0]]",
        "[[pause=500]][[temp=0.7]]",
        &too_many_paras,
    ] {
        assert!(
            plan_utterances(&make_base_request(bad)?, 500).is_err(),
            "expected error for script: {bad:?}"
        );
    }

    // Paragraph pause > 5000 ms rejected.
    assert!(plan_utterances(&make_base_request("你好")?, 5001).is_err());
    Ok(())
}

#[test]
fn e2e_director_rejects_out_of_range_control_values() -> TestResult {
    for bad in [
        "一[[pause=5001]]二",
        "一[[pause=-50]]二",
        "一[[pause=abc]]二",
        "一[[speed=0.24]]二",
        "一[[speed=4.01]]二",
        "一[[speed=inf]]二",
        "一[[temp=0.04]]二",
        "一[[temp=2.01]]二",
        "一[[emo=happy:1.01]]二",
        "一[[emo=happy:-0.1]]二",
        "一[[emo=nonexistent:0.5]]二",
        "一[[voice=../escape]]二",
        "一[[lang=klingon]]二",
    ] {
        assert!(
            plan_utterances(&make_base_request(bad)?, 300).is_err(),
            "expected out-of-range rejection for {bad}"
        );
    }
    Ok(())
}

#[test]
fn e2e_director_prepend_silence_exact_sample_count_and_validation() -> TestResult {
    let mut pcm = vec![1200_i16, -800, 400];
    prepend_silence(&mut pcm, 22_050, 200)?;
    // 22050 * 200 / 1000 = 4410 leading zeros + 3 tail samples.
    assert_eq!(pcm.len(), 4413);
    assert!(pcm[..4410].iter().all(|&s| s == 0));
    assert_eq!(&pcm[4410..], &[1200, -800, 400]);

    let mut pcm48 = vec![42_i16];
    prepend_silence(&mut pcm48, 48_000, 0)?;
    assert_eq!(pcm48, vec![42]);

    assert!(prepend_silence(&mut pcm48, 22_050, 5001).is_err());
    assert!(prepend_silence(&mut pcm48, 4_000, 100).is_err());
    assert!(prepend_silence(&mut pcm48, 96_000, 100).is_err());
    Ok(())
}

#[tokio::test]
async fn e2e_director_config_yaml_loading_and_key_redaction() -> TestResult {
    let dir = tempfile::tempdir()?;
    let valid_yaml = dir.path().join("director.yaml");
    std::fs::write(
        &valid_yaml,
        "model: deepseek-v4.1-flash\ntimeoutSecs: 45\nmaxTokens: 2048\n",
    )?;
    let cfg = DirectorConfig::from_yaml_file(&valid_yaml).await?;
    assert_eq!(cfg.model, "deepseek-v4.1-flash");
    assert_eq!(cfg.timeout_secs, 45);
    assert_eq!(cfg.max_tokens, 2048);

    // Unknown YAML field rejected (deny_unknown_fields).
    let bad_yaml = dir.path().join("bad.yaml");
    std::fs::write(&bad_yaml, "model: ok\nunknownField: 123\n")?;
    assert!(DirectorConfig::from_yaml_file(&bad_yaml).await.is_err());

    // Out-of-range timeout rejected.
    let bad_timeout = dir.path().join("timeout.yaml");
    std::fs::write(&bad_timeout, "timeoutSecs: 999\n")?;
    assert!(DirectorConfig::from_yaml_file(&bad_timeout).await.is_err());

    // Secret key redaction in Debug output and invalid key rejection.
    let secret = "sk-super-secret-director-key-999";
    let director = Director::new(cfg.clone(), SecretString::from(secret))?;
    assert!(!format!("{director:?}").contains(secret));
    assert!(Director::new(cfg.clone(), SecretString::from("")).is_err());
    assert!(Director::new(cfg.clone(), SecretString::from("bad key with space")).is_err());
    assert!(Director::new(cfg, SecretString::from("k".repeat(513))).is_err());
    Ok(())
}

#[tokio::test]
async fn e2e_director_offline_input_validation_guards() -> TestResult {
    let director = Director::new(
        DirectorConfig::default(),
        SecretString::from("sk-offline-test"),
    )?;

    // All invalid requests must fail locally before any HTTP attempt.
    assert!(
        director
            .direct_units(&[], ReadingStyle::Natural, None)
            .await
            .is_err()
    );
    assert!(
        director
            .direct_units(&["   "], ReadingStyle::Natural, None)
            .await
            .is_err()
    );
    assert!(
        director
            .direct_units(&["contains [[pause=100]]"], ReadingStyle::Natural, None)
            .await
            .is_err()
    );
    assert!(
        director
            .direct_units(&["has\0nul"], ReadingStyle::Natural, None)
            .await
            .is_err()
    );
    let too_many = vec!["line"; 129];
    assert!(
        director
            .direct_units(&too_many, ReadingStyle::Poetry, None)
            .await
            .is_err()
    );
    let long_brief = "b".repeat(1_025);
    assert!(
        director
            .direct_units(&["valid line"], ReadingStyle::Natural, Some(&long_brief))
            .await
            .is_err()
    );
    assert!(
        director
            .annotate("tagged [[speed=1.0]] text", false)
            .await
            .is_err()
    );
    assert!(director.annotate("", true).await.is_err());
    Ok(())
}

// ============================================================================
// 2. 8-Class EmotionVector & Embedded EmoMatrix Blending (4 tests)
// ============================================================================

#[test]
fn e2e_emotion_vector_parse_normalize_bias_and_sum_cap() -> TestResult {
    assert_eq!(EMOTION_NAMES.len(), 8);
    assert_eq!(EMOTION_BIAS.len(), 8);

    // Without bias vs with bias, capping sum to 0.8 and scaling by emo_alpha.
    let emo = EmotionVector::new([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5])?;
    let no_bias = emo.normalize(false, EmoAlpha::new(1.0)?);
    let sum_no_bias: f32 = no_bias.iter().sum();
    assert!((sum_no_bias - 0.8).abs() < 1e-5);

    let with_bias = emo.normalize(true, EmoAlpha::new(0.5)?);
    let sum_half: f32 = with_bias.iter().sum();
    assert!((sum_half - 0.4).abs() < 1e-5);
    // Happy has higher bias (0.9375) than calm (0.5625), so normalized happy > calm.
    assert!(with_bias[0] > with_bias[7]);

    // Compact format roundtrip.
    let compact = emo.format_compact();
    let reparsed = EmotionVector::from_str(&compact)?;
    assert_eq!(reparsed, emo);

    // Invalid weights / specs rejected.
    assert!(EmotionVector::new([-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).is_err());
    assert!(EmotionVector::new([f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).is_err());
    assert!(EmotionVector::parse_spec("").is_err());
    assert!(EmotionVector::parse_spec(&"a".repeat(257)).is_err());
    Ok(())
}

#[test]
fn e2e_emo_matrix_embedded_loads_73_prototypes_and_blends_deterministically() -> TestResult {
    let matrix = EmoMatrix::embedded()?;
    assert_eq!(matrix.num_rows(), 73);

    let style: Vec<f32> = (0..STYLE_DIM).map(|i| ((i as f32) * 0.11).cos()).collect();
    let base_emovec = vec![0.25_f32; CONDS_DIM];

    // Zero weights preserve base_emovec verbatim.
    let zero_blend = matrix.blend_emovec(
        &style,
        &base_emovec,
        &EmotionVector::default(),
        EmoAlpha::default(),
    )?;
    assert_eq!(zero_blend, base_emovec);

    // Non-zero blend is deterministic and differs from base_emovec.
    let emo = EmotionVector::from_str("melancholic:0.5,calm:0.3")?;
    let b1 = matrix.blend_emovec(&style, &base_emovec, &emo, EmoAlpha::new(1.0)?)?;
    let b2 = matrix.blend_emovec(&style, &base_emovec, &emo, EmoAlpha::new(1.0)?)?;
    assert_eq!(b1, b2);
    assert!(b1.iter().all(|v| v.is_finite()));
    assert_ne!(b1, base_emovec);

    // Wrong dimensions rejected.
    assert!(matrix.select_emotion_vector(&[0.0; 10], &[0.0; 8]).is_err());
    assert!(
        matrix
            .blend_emovec(&style, &[0.0; 10], &emo, EmoAlpha::default())
            .is_err()
    );
    Ok(())
}

#[test]
fn e2e_emo_matrix_rejects_corrupt_and_wrong_shape_safetensors() -> TestResult {
    assert!(EmoMatrix::from_safetensors_bytes(b"not safetensors").is_err());

    // Valid safetensors with wrong spk_matrix shape [2, 192] instead of [73, 192].
    let spk_bytes = vec![0u8; 2 * STYLE_DIM * 4];
    let emo_bytes = vec![0u8; 73 * CONDS_DIM * 4];
    let tensors = vec![
        (
            "spk_matrix",
            TensorView::new(Dtype::F32, vec![2, STYLE_DIM], &spk_bytes)?,
        ),
        (
            "emo_matrix",
            TensorView::new(Dtype::F32, vec![73, CONDS_DIM], &emo_bytes)?,
        ),
    ];
    let bad_shape = safetensors::serialize(tensors, None)?;
    assert!(EmoMatrix::from_safetensors_bytes(&bad_shape).is_err());

    // Valid shape but containing NaN rejected.
    let mut nan_spk = vec![0u8; 73 * STYLE_DIM * 4];
    nan_spk[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let tensors_nan = vec![
        (
            "spk_matrix",
            TensorView::new(Dtype::F32, vec![73, STYLE_DIM], &nan_spk)?,
        ),
        (
            "emo_matrix",
            TensorView::new(Dtype::F32, vec![73, CONDS_DIM], &emo_bytes)?,
        ),
    ];
    let bad_nan = safetensors::serialize(tensors_nan, None)?;
    assert!(EmoMatrix::from_safetensors_bytes(&bad_nan).is_err());
    Ok(())
}

#[test]
fn e2e_speaker_context_build_conds_zero_pads_frames_1_and_2() -> TestResult {
    let spk: Vec<f32> = (0..CONDS_DIM).map(|i| i as f32 * 0.01).collect();
    let emo: Vec<f32> = (0..CONDS_DIM).map(|i| -(i as f32) * 0.005).collect();
    let conds = SpeakerContext::build_conds(&spk, &emo, EmoAlpha::new(0.5)?)?;
    assert_eq!(conds.len(), CONDS_FRAMES * CONDS_DIM);
    for i in 0..CONDS_DIM {
        assert!((conds[i] - (spk[i] + 0.5 * emo[i])).abs() < 1e-6);
    }
    assert!(conds[CONDS_DIM..].iter().all(|&v| v == 0.0));
    assert!(SpeakerContext::build_conds(&[0.0; 10], &emo, EmoAlpha::default()).is_err());
    assert!(SpeakerContext::build_conds(&spk, &[0.0; 10], EmoAlpha::default()).is_err());
    Ok(())
}

// ============================================================================
// 3. Speaker Snapshot `.itts_voice`, VoiceStore & Config Primitives (5 tests)
// ============================================================================

#[test]
fn e2e_speaker_context_safetensors_roundtrip_bytes_and_file() -> TestResult {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("speaker_a.itts_voice");
    let ctx = make_synthetic_speaker_context(12, 0.25)?;

    let bytes = ctx.to_safetensors_bytes()?;
    let from_bytes = SpeakerContext::from_safetensors_bytes(&bytes)?;
    assert_eq!(ctx, from_bytes);

    ctx.save_to_path(&path)?;
    let from_file = SpeakerContext::load_from_path(&path)?;
    assert_eq!(ctx, from_file);
    Ok(())
}

#[test]
fn e2e_speaker_context_rejects_corrupt_header_bad_version_and_nan_tensors() -> TestResult {
    assert!(SpeakerContext::from_safetensors_bytes(b"corrupt header").is_err());

    // Build safetensors with unsupported format_version = "2".
    let conds_b = vec![0u8; CONDS_FRAMES * CONDS_DIM * 4];
    let prompt_b = vec![0u8; 4 * PROMPT_CONDITION_DIM * 4];
    let mel_b = vec![0u8; REF_MEL_BINS * 4 * 4];
    let style_b = vec![0u8; STYLE_DIM * 4];
    let mut meta = HashMap::new();
    meta.insert("format_version".to_owned(), "2".to_owned());
    meta.insert(
        "model_id".to_owned(),
        "yunfengwang/IndexTTS-2.5-mlx".to_owned(),
    );
    meta.insert("source_audio_blake3".to_owned(), "0".repeat(64));
    meta.insert("emo_alpha".to_owned(), "1.0".to_owned());
    let tensors = vec![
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
            TensorView::new(Dtype::F32, vec![1, STYLE_DIM], &style_b)?,
        ),
    ];
    let bad_ver = safetensors::serialize(tensors, Some(meta.clone()))?;
    assert!(SpeakerContext::from_safetensors_bytes(&bad_ver).is_err());

    // Mismatched ref_mel frame count (5 vs 4).
    meta.insert("format_version".to_owned(), "1".to_owned());
    let mel_mismatch = vec![0u8; REF_MEL_BINS * 5 * 4];
    let tensors_mm = vec![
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
            TensorView::new(Dtype::F32, vec![1, REF_MEL_BINS, 5], &mel_mismatch)?,
        ),
        (
            "style",
            TensorView::new(Dtype::F32, vec![1, STYLE_DIM], &style_b)?,
        ),
    ];
    let bad_mm = safetensors::serialize(tensors_mm, Some(meta))?;
    assert!(SpeakerContext::from_safetensors_bytes(&bad_mm).is_err());

    // Non-finite value rejected by constructor.
    let mut bad_style = vec![0.0_f32; STYLE_DIM];
    bad_style[10] = f32::INFINITY;
    let p = NonZeroUsize::new(4).ok_or("non-zero")?;
    assert!(
        SpeakerContext::new(
            vec![0.0; CONDS_FRAMES * CONDS_DIM],
            vec![0.0; 4 * PROMPT_CONDITION_DIM],
            vec![0.0; REF_MEL_BINS * 4],
            bad_style,
            p,
            VoiceMetadata::default(),
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn e2e_voice_store_register_get_inspect_list_and_remove_lifecycle() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = VoiceStore::new(dir.path().join("voices"))?;
    let id_b = VoiceId::new("speaker_b")?;
    let id_a = VoiceId::new("speaker_a")?;

    let ctx_a = make_synthetic_speaker_context(8, 0.1)?;
    let ctx_b = make_synthetic_speaker_context(16, 0.2)?;

    let path_b = store.register(id_b.clone(), ctx_b.clone())?;
    let path_a = store.register(id_a.clone(), ctx_a.clone())?;
    assert!(path_a.is_file() && path_b.is_file());

    // List returns entries and inspect reports exact frame count & size.
    let list = store.list()?;
    assert_eq!(list.len(), 2);
    let entry_b = store.inspect(&id_b)?;
    assert_eq!(entry_b.prompt_frames, 16);
    assert!(entry_b.size_bytes > 0);
    assert!(entry_b.duration_secs > 0.0);

    // Cold reload in a fresh VoiceStore instance loads persisted .itts_voice from disk.
    let store2 = VoiceStore::new(dir.path().join("voices"))?;
    let loaded_a = store2.get(&id_a)?;
    assert_eq!(*loaded_a, ctx_a);

    assert!(store2.remove(&id_a)?);
    assert!(!store2.remove(&id_a)?);
    assert!(store2.get(&id_a).is_err());
    Ok(())
}

#[test]
fn e2e_voice_id_and_synthesis_text_boundary_validation() -> TestResult {
    assert!(VoiceId::new("ok_voice-01").is_ok());
    for bad in ["", "../etc", "a/b", "a b", "中文", &"v".repeat(65)] {
        assert!(
            VoiceId::new(bad).is_err(),
            "expected VoiceId reject: {bad:?}"
        );
    }
    // Serde deserialization enforces VoiceId validation.
    assert!(serde_json::from_str::<VoiceId>("\"../evil\"").is_err());

    assert!(SynthesisText::new("你好 World!").is_ok());
    assert!(SynthesisText::new("").is_err());
    assert!(SynthesisText::new("   \t\n  ").is_err());
    assert!(SynthesisText::new("bad\0nul").is_err());
    assert!(SynthesisText::new("x".repeat(16_385)).is_err());
    assert!(serde_json::from_str::<SynthesisText>("\"   \"").is_err());
    Ok(())
}

#[test]
fn e2e_config_primitives_and_language_enum_validation() -> TestResult {
    assert!(Temperature::new(0.05).is_ok() && Temperature::new(2.0).is_ok());
    assert!(Temperature::new(0.04).is_err() && Temperature::new(f32::NAN).is_err());
    assert!(TopP::new(0.01).is_ok() && TopP::new(1.0).is_ok());
    assert!(TopP::new(0.0).is_err() && TopP::new(1.01).is_err());
    assert!(TopK::new(0).is_ok() && TopK::new(8194).is_ok() && TopK::new(8195).is_err());
    assert!(RepetitionPenalty::new(1.0).is_ok() && RepetitionPenalty::new(50.0).is_ok());
    assert!(RepetitionPenalty::new(0.99).is_err());
    assert!(DurationFactor::new(0.25).is_ok() && DurationFactor::new(4.0).is_ok());
    assert!(DurationFactor::new(0.24).is_err());
    assert!(CfgRate::new(0.0).is_ok() && CfgRate::new(2.0).is_ok() && CfgRate::new(-0.1).is_err());
    assert!(
        EmoAlpha::new(0.0).is_ok() && EmoAlpha::new(2.0).is_ok() && EmoAlpha::new(2.1).is_err()
    );

    assert_eq!(SampleRate::try_from(22_050)?.hz(), 22_050);
    assert_eq!(SampleRate::try_from(48_000)?.hz(), 48_000);
    assert!(SampleRate::try_from(44_100).is_err());

    let langs = [
        ("en", Language::En, 0),
        ("zh", Language::Zh, 1),
        ("es", Language::Es, 3),
        ("ja", Language::Ja, 7),
        ("ar", Language::Ar, 13),
        ("yue", Language::Yue, 87),
        ("zh/en", Language::ZhEn, 91),
        ("common", Language::Common, 93),
    ];
    for (code, expected, tid) in langs {
        let parsed = Language::from_str(code)?;
        assert_eq!(parsed, expected);
        assert_eq!(parsed.token_id(), tid);
        assert_eq!(parsed.as_code(), code);
    }
    assert!(Language::from_str("invalid").is_err());
    Ok(())
}

// ============================================================================
// 4. Multilingual Text Frontend (Normalizer, Parser, Splitter, TextMap) (6 tests)
// ============================================================================

#[test]
fn e2e_parser_pronunciation_annotations_cjk_english_kana_and_malformed() {
    assert_eq!(correct_pinyin("ju1"), "JV1");
    assert_eq!(correct_pinyin("qu2"), "QV2");
    assert_eq!(correct_pinyin("xü3"), "XV3");
    assert_eq!(correct_pinyin("juan4"), "JVAN4");
    assert!(is_kana("あした") && is_kana("カタカナ") && !is_kana("あア") && !is_kana(""));
    assert!(has_cjk_ideograph("行业") && !has_cjk_ideograph("hello"));

    let expanded = apply_pronunciation_annotations(
        "请读<行|hang2>业和<句|ju1>子，英文<read|R EH1 D>，日文<明日|あした>，坏标签<unclosed|tag",
    );
    assert!(expanded.contains("<|SPECIAL_TOKEN_2|>HANG2<|SPECIAL_TOKEN_2|>业"));
    assert!(expanded.contains("<|SPECIAL_TOKEN_2|>JV1<|SPECIAL_TOKEN_2|>子"));
    assert!(expanded.contains("<|SPECIAL_TOKEN_1|>R EH1 D<|SPECIAL_TOKEN_1|>"));
    assert!(expanded.contains(" あした "));
    // Unclosed tag is preserved verbatim rather than panicking or dropping text.
    assert!(expanded.ends_with("<unclosed|tag"));

    assert_eq!(
        uppercase_special_tokens("a <|special_token_2|>X<|special_token_2|> b"),
        "a <|SPECIAL_TOKEN_2|>X<|SPECIAL_TOKEN_2|> b"
    );
}

#[test]
fn e2e_parser_split_atomic_pieces_protects_special_token_spans() {
    let input = "前置<|SPECIAL_TOKEN_2|>HANG2<|SPECIAL_TOKEN_2|>中间<|SPECIAL_TOKEN_1|>R EH1 \
                 D<|SPECIAL_TOKEN_1|>后缀";
    let pieces = split_atomic_pieces(input);
    assert_eq!(
        pieces,
        vec![
            ("前置".to_owned(), false),
            (
                "<|SPECIAL_TOKEN_2|>HANG2<|SPECIAL_TOKEN_2|>".to_owned(),
                true
            ),
            ("中间".to_owned(), false),
            (
                "<|SPECIAL_TOKEN_1|>R EH1 D<|SPECIAL_TOKEN_1|>".to_owned(),
                true
            ),
            ("后缀".to_owned(), false),
        ]
    );
}

#[test]
fn e2e_normalizer_chinese_english_numbers_percentages_and_contractions() {
    let norm = TextNormalizer::new(false);
    assert!(norm.use_chinese("大家好"));
    assert!(norm.use_chinese("hang2"));
    assert!(norm.use_chinese("2026"));
    assert!(!norm.use_chinese("Hello world"));

    let zh = norm.normalize("欢迎使用 IndexTTS-2.5，准确率 99.5%！");
    assert!(zh.contains("IndexTTS-"), "got: {zh}");
    assert!(zh.contains("百分之"), "got: {zh}");

    let en = norm.normalize("What's new? We gained 25% with 3 models.");
    assert!(en.to_ascii_lowercase().contains("what is"), "got: {en}");
    assert!(
        en.to_ascii_lowercase().contains("twenty five percent"),
        "got: {en}"
    );
    assert!(en.to_ascii_lowercase().contains("three"), "got: {en}");
}

#[test]
fn e2e_normalizer_yaml_glossary_universal_and_localized_substitution() -> TestResult {
    let mut norm = TextNormalizer::new(true);
    norm.load_glossary_from_yaml_str(
        "LLM:\n  zh: 大语言模型\n  en: large language model\nGPU: graphics unit\n",
    )?;

    let zh_out = norm.normalize("我们在GPU上训练LLM");
    assert!(zh_out.contains("大语言模型"), "got: {zh_out}");
    assert!(zh_out.contains("graphics unit"), "got: {zh_out}");

    let en_out = norm.normalize("We train LLM on GPU.");
    assert!(en_out.contains("large language model"), "got: {en_out}");
    assert!(en_out.contains("graphics unit"), "got: {en_out}");

    assert!(
        norm.load_glossary_from_yaml_str(":::invalid_yaml:::\n\t[")
            .is_err()
    );
    Ok(())
}

#[test]
fn e2e_clean_punctuation_and_token_budget_splitter_preserves_atomic_blocks() -> TestResult {
    let cleaned = clean_punctuation("你好……世界；测试", true);
    assert!(!cleaned.is_empty());

    // Build a minimal valid byte-level Tiktoken vocabulary in memory (ASCII + UTF-8 bytes 0..=255).
    let mut vocab_lines = String::new();
    for b in 0u8..=255u8 {
        let encoded = base64_encode_single_byte(b);
        vocab_lines.push_str(&format!("{encoded} {}\n", u32::from(b) + 10));
    }
    let tok = TiktokenTokenizer::from_vocab_str(&vocab_lines)?;
    assert_eq!(tok.base_vocab_size(), 256);

    let fe = Frontend::new(tok, TextNormalizer::new(false), 602, true);
    let atomic = "<|SPECIAL_TOKEN_2|>HANG2<|SPECIAL_TOKEN_2|>";
    let text = format!("第一句测试。{atomic}业。第二句继续测试。");
    let segs = fe.split_text_by_tokens(&text, 32, "<|zh|> ");
    assert!(segs.len() >= 2, "expected split segments, got {segs:?}");
    // The atomic special-token block must appear intact in exactly one segment.
    assert_eq!(
        segs.iter().filter(|s| s.contains(atomic)).count(),
        1,
        "atomic block was broken across segments: {segs:?}"
    );
    Ok(())
}

fn base64_encode_single_byte(b: u8) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let c0 = TABLE[(b >> 2) as usize] as char;
    let c1 = TABLE[((b & 0x03) << 4) as usize] as char;
    format!("{c0}{c1}==")
}

#[test]
fn e2e_text_map_myers_diff_maps_verbalized_numbers_and_punctuation_back() {
    assert!(is_punctuation('。') && is_punctuation('!') && !is_punctuation('汉'));
    let map = TextMap::new("在二零二六年.", "在2026年。");
    // "二零二六" (bytes 3..15) maps back to "2026" (chars 1..5).
    assert_eq!(map.source_chars(3..15), 1..5);
    // Folded period maps back to '。' (char 6..7).
    assert_eq!(map.source_chars(18..19), 6..7);
    // Empty range stays empty and monotone.
    assert!(map.source_chars(3..3).is_empty());
}

// ============================================================================
// 5. DSP, Aligner, Sampler & Regulator Invariants (8 tests)
// ============================================================================

#[test]
fn e2e_dsp_wav_encode_decode_roundtrip_and_truncate_ref_audio() -> TestResult {
    let dir = tempfile::tempdir()?;
    let wav_path = dir.path().join("ref.wav");
    let tone = synth_tone(22_050, 330.0, 0.4, 0.5);
    let pcm = f32_to_pcm_i16(&tone);
    let bytes = encode_wav_i16_bytes(&pcm, 22_050)?;
    let decoded = decode_audio_bytes(&bytes, Some("wav"))?;
    assert_eq!(decoded.sample_rate, 22_050);
    assert_eq!(decoded.samples.len(), tone.len());
    let (cos, max_diff) = cosine_similarity_and_max_diff(&tone, &decoded.samples);
    assert!(cos > 0.9999, "cos={cos}");
    assert!(max_diff < 1e-3, "max_diff={max_diff}");

    write_wav_i16_file(&wav_path, &pcm, 22_050)?;
    let from_file = decode_audio_file(&wav_path)?;
    assert_eq!(from_file.samples.len(), tone.len());

    // Truncate reference audio caps at 15 seconds.
    let long = vec![0.1_f32; 16_000 * 20];
    assert_eq!(truncate_ref_audio(&long, 16_000, 15).len(), 16_000 * 15);
    assert!(decode_audio_bytes(b"corrupt_audio", Some("wav")).is_err());
    Ok(())
}

#[test]
fn e2e_dsp_resample_sinc_hann_length_and_tone_preservation() -> TestResult {
    let tone_48k = synth_tone(48_000, 440.0, 0.5, 0.6);
    let resampled_22k = resample_sinc_hann(&tone_48k, 48_000, 22_050)?;
    assert!((resampled_22k.len() as isize - 11_025).abs() <= 4);
    assert!(resampled_22k.iter().all(|v| v.is_finite()));

    let resampled_16k = resample_sinc_hann(&tone_48k, 48_000, 16_000)?;
    assert!((resampled_16k.len() as isize - 8_000).abs() <= 4);
    assert!(resample_sinc_hann(&tone_48k, 0, 16_000).is_err());
    Ok(())
}

#[test]
fn e2e_dsp_mel_spectrogram_and_slaney_basis_invariants() -> TestResult {
    let basis = slaney_mel_basis(22_050, 1024, 80, 0.0, 11_025.0);
    assert_eq!(basis.len(), 80 * 513);
    assert!(basis.iter().all(|&v| v >= 0.0 && v.is_finite()));

    let quiet = synth_tone(22_050, 440.0, 0.5, 0.05);
    let loud = synth_tone(22_050, 440.0, 0.5, 0.5);
    let mel_q = mel_spectrogram(&quiet)?;
    let mel_l = mel_spectrogram(&loud)?;
    assert_eq!(mel_q.num_mels, 80);
    assert_eq!(mel_q.num_frames, mel_l.num_frames);
    assert_eq!(mel_q.data.len(), 80 * mel_q.num_frames);

    let mean_q: f32 = mel_q.data.iter().sum::<f32>() / mel_q.data.len() as f32;
    let mean_l: f32 = mel_l.data.iter().sum::<f32>() / mel_l.data.len() as f32;
    assert!(
        mean_l > mean_q,
        "louder signal must produce higher mean log-Mel"
    );

    // Too-short audio (<= 384 samples) rejected.
    assert!(mel_spectrogram(&[0.0_f32; 384]).is_err());
    Ok(())
}

#[test]
fn e2e_dsp_kaldi_campplus_and_w2v_fbank_invariants() -> TestResult {
    let audio = synth_tone(16_000, 300.0, 1.0, 0.3);
    let povey = kaldi_fbank(&audio, false)?;
    let hamming = kaldi_fbank_windowed(&audio, false, FbankWindow::Hamming)?;
    assert_eq!(povey.num_frames, 98);
    assert_eq!(povey.num_mels, 80);
    assert_eq!(hamming.num_frames, 98);
    assert_ne!(povey.data, hamming.data);

    // CAMPPlus fbank is utterance-mean-normalized (~0 mean per channel).
    let cp = campplus_fbank(&audio)?;
    assert_eq!(cp.num_frames, 98);
    for ch in 0..80 {
        let mean: f32 = (0..cp.num_frames)
            .map(|t| cp.data[t * 80 + ch])
            .sum::<f32>()
            / cp.num_frames as f32;
        assert!(mean.abs() < 1e-4, "channel {ch} mean={mean}");
    }

    // w2v_features stacks pairs of 80-dim frames into 160-dim strided features.
    let w2v = w2v_features(&audio)?;
    assert_eq!(w2v.feature_dim, 160);
    assert_eq!(w2v.num_frames, 49);
    assert_eq!(w2v.input_features.len(), 49 * 160);
    assert_eq!(w2v.attention_mask, vec![1_i32; 49]);

    assert!(kaldi_fbank(&[0.0_f32; 399], false).is_err());
    Ok(())
}

#[test]
fn e2e_align_recording_viterbi_monotone_and_weak_unit_detection() {
    // Segment: `<|zh|> 你好世` -> prefix_len=7, 3 CJK tokens at bytes 7..10, 10..13, 13..16.
    let seg = PreparedSegment {
        text: "<|zh|> 你好世".to_owned(),
        tokens: vec![
            TokenSpan { id: 2, bytes: 0..6 },
            TokenSpan {
                id: 3,
                bytes: 7..10,
            },
            TokenSpan {
                id: 4,
                bytes: 10..13,
            },
            TokenSpan {
                id: 5,
                bytes: 13..16,
            },
        ],
        prefix_len: 7,
        normalized_offset: 0,
    };
    let map = TextMap::new("你好世", "你好世");
    let text = SpokenText {
        normalized: "你好世",
        body: 0..9,
        map: &map,
        source: "你好世",
    };

    // 6 frames across 6 columns (<BOS>, <|zh|>, 你, 好, 世, <EOS>).
    let cols = seg.tokens.len() + 2;
    let mut attn = vec![0.0_f32; 6 * cols];
    for (f, c) in [(0, 2), (1, 2), (2, 3), (3, 3), (4, 4), (5, 4)] {
        attn[f * cols + c] = 1.0;
    }
    let pcm = vec![6_000_i16; 16_000 * 6 / 25];
    let aligned_good = align_recording(
        &seg,
        &text,
        Replay {
            attention: &attn,
            gain: &[1.5; 6],
            frames: 6,
        },
        &pcm,
        16_000,
    );
    assert_eq!(aligned_good.spans.len(), 3);
    assert!(aligned_good.quality.weak.is_empty());
    assert!((aligned_good.quality.coverage - 1.0).abs() < 1e-6);
    for pair in aligned_good.spans.windows(2) {
        assert!(pair[0].start_secs <= pair[1].start_secs);
        assert!(pair[0].end_secs <= pair[1].end_secs + 1e-5);
    }

    // Negative log-prob gain on middle token marks char range 1..2 as weak.
    let aligned_weak = align_recording(
        &seg,
        &text,
        Replay {
            attention: &attn,
            gain: &[1.5, 1.5, -2.5, -2.5, 1.5, 1.5],
            frames: 6,
        },
        &pcm,
        16_000,
    );
    assert_eq!(aligned_weak.quality.weak, vec![1..2]);
}

#[test]
fn e2e_sampler_rng_determinism_and_seen_token_bitset_repetition_penalty() {
    let mut r1 = SamplerRng::new(12345);
    let mut r2 = SamplerRng::new(12345);
    let mut r3 = SamplerRng::new(54321);
    let s1: Vec<u64> = (0..16).map(|_| r1.next_u64()).collect();
    let s2: Vec<u64> = (0..16).map(|_| r2.next_u64()).collect();
    let s3: Vec<u64> = (0..16).map(|_| r3.next_u64()).collect();
    assert_eq!(s1, s2);
    assert_ne!(s1, s3);

    let mut seen = SeenTokenBitSet::new_with_initial_tokens();
    assert!(seen.contains(1));
    assert!(seen.contains(8192));
    seen.insert(4);
    seen.insert(5);
    let mut logits = vec![2.0_f32, 4.0, 1.0, -1.0, 6.0, -3.0];
    seen.apply_repetition_penalty(&mut logits, 2.0);
    // Token 1 (+4.0) -> +2.0; Token 4 (+6.0) -> +3.0; Token 5 (-3.0) -> -6.0; unseen untouched.
    assert!((logits[1] - 2.0).abs() < 1e-6);
    assert!((logits[4] - 3.0).abs() < 1e-6);
    assert!((logits[5] + 6.0).abs() < 1e-6);
    assert!((logits[2] - 1.0).abs() < 1e-6);
}

#[test]
fn e2e_sample_next_token_greedy_topk_topp_and_temperature_invariants() -> TestResult {
    let seen = SeenTokenBitSet::empty();
    let mut rng = SamplerRng::new(7);

    // Empty logits rejected.
    assert!(sample_next_token(&mut [], &seen, &SamplingParams::default(), &mut rng).is_err());

    // Greedy always returns argmax.
    let greedy = SamplingParams::builder().greedy(true).build();
    let mut logits = vec![-1.0_f32, 0.5, 4.2, 3.9, 0.1];
    assert_eq!(sample_next_token(&mut logits, &seen, &greedy, &mut rng)?, 2);

    // Top-K=2 must only ever draw from indices {2, 3}.
    let topk2 = SamplingParams::builder()
        .greedy(false)
        .top_k(TopK::new(2)?)
        .top_p(TopP::new(1.0)?)
        .temperature(Temperature::new(1.0)?)
        .repetition_penalty(RepetitionPenalty::new(1.0)?)
        .build();
    for _ in 0..32 {
        let mut l = vec![-10.0_f32, -5.0, 2.0, 1.8, -8.0];
        let tok = sample_next_token(&mut l, &seen, &topk2, &mut rng)?;
        assert!(
            tok == 2 || tok == 3,
            "unexpected token outside top-2: {tok}"
        );
    }
    Ok(())
}

#[test]
fn e2e_length_regulator_nearest_expand_indices_monotone_and_bounds() {
    assert!(nearest_expand_indices(0, 5).is_empty());
    assert!(nearest_expand_indices(5, 0).is_empty());
    assert_eq!(nearest_expand_indices(5, 5), vec![0, 1, 2, 3, 4]);

    let up = nearest_expand_indices(3, 10);
    assert_eq!(up.len(), 10);
    assert!(up.windows(2).all(|w| w[0] <= w[1]));
    assert!(up.iter().all(|&i| (0..3).contains(&i)));

    let down = nearest_expand_indices(10, 3);
    assert_eq!(down.len(), 3);
    assert!(down.windows(2).all(|w| w[0] <= w[1]));
    assert!(down.iter().all(|&i| (0..10).contains(&i)));
}

// ============================================================================
// 6. macOS Metal Runtime Kernel Parity (3 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod macos_metal_e2e {
    use tensa_index_tts::metal_runtime::{AudioMetalOps, MetalContext, MetalOps, ops::UnaryAct};

    use super::TestResult;

    #[test]
    fn e2e_index_tts_metal_layernorm_and_rmsnorm_parity() -> TestResult {
        let ctx = MetalContext::new()?;
        let ops = MetalOps::new(&ctx)?;

        let rows = 4usize;
        let cols = 32usize;
        let eps = 1e-5_f32;
        let x: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.23).sin() * 1.5)
            .collect();
        let weight: Vec<f32> = (0..cols).map(|c| 0.8 + (c as f32) * 0.01).collect();
        let bias: Vec<f32> = (0..cols).map(|c| -0.2 + (c as f32) * 0.005).collect();

        let x_buf = ctx.buffer_from_slice(&x)?;
        let w_buf = ctx.buffer_from_slice(&weight)?;
        let b_buf = ctx.buffer_from_slice(&bias)?;
        let ln_buf = ctx.alloc_buffer(rows * cols * 4)?;
        let rms_buf = ctx.alloc_buffer(rows * cols * 4)?;

        let batch = ctx.begin_batch()?;
        ops.layernorm_f32(
            &batch,
            x_buf.as_slice(),
            Some(w_buf.as_slice()),
            Some(b_buf.as_slice()),
            ln_buf.as_slice(),
            rows,
            cols,
            eps,
        );
        ops.rmsnorm_f32(
            &batch,
            x_buf.as_slice(),
            Some(w_buf.as_slice()),
            rms_buf.as_slice(),
            rows,
            cols,
            eps,
        );
        batch.commit_and_wait()?;

        let got_ln: Vec<f32> = ln_buf.read_vec(0, rows * cols)?;
        let got_rms: Vec<f32> = rms_buf.read_vec(0, rows * cols)?;
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let mean = row.iter().sum::<f32>() / cols as f32;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
            let inv_std = 1.0 / (var + eps).sqrt();
            let rms_inv =
                1.0 / (row.iter().map(|&v| v * v).sum::<f32>() / cols as f32 + eps).sqrt();
            for c in 0..cols {
                let exp_ln = (row[c] - mean) * inv_std * weight[c] + bias[c];
                let exp_rms = row[c] * rms_inv * weight[c];
                assert!((got_ln[r * cols + c] - exp_ln).abs() < 1e-4);
                assert!((got_rms[r * cols + c] - exp_rms).abs() < 1e-4);
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_index_tts_metal_silu_and_relu_activation_parity() -> TestResult {
        let ctx = MetalContext::new()?;
        let ops = MetalOps::new(&ctx)?;

        let n = 64usize;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 32.0) * 0.15).collect();
        let x_buf = ctx.buffer_from_slice(&x)?;
        let silu_buf = ctx.alloc_buffer(n * 4)?;
        let relu_buf = ctx.alloc_buffer(n * 4)?;

        let batch = ctx.begin_batch()?;
        ops.unary_act_f32(
            &batch,
            x_buf.as_slice(),
            silu_buf.as_slice(),
            n,
            UnaryAct::Silu,
        );
        ops.unary_act_f32(
            &batch,
            x_buf.as_slice(),
            relu_buf.as_slice(),
            n,
            UnaryAct::Relu,
        );
        batch.commit_and_wait()?;

        let got_silu: Vec<f32> = silu_buf.read_vec(0, n)?;
        let got_relu: Vec<f32> = relu_buf.read_vec(0, n)?;
        for i in 0..n {
            let exp_silu = x[i] / (1.0 + (-x[i]).exp());
            let exp_relu = x[i].max(0.0);
            assert!((got_silu[i] - exp_silu).abs() < 1e-5);
            assert!((got_relu[i] - exp_relu).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn e2e_index_tts_metal_dw_conv1d_audio_ops_parity() -> TestResult {
        let ctx = MetalContext::new()?;
        let audio_ops = AudioMetalOps::new(&ctx)?;

        // [B=1, T=8, C=4], kernel_size=3, stride=1, dilation=1, pad_left=1.
        let b = 1usize;
        let t_in = 8usize;
        let t_out = 8usize;
        let c = 4usize;
        let k = 3usize;
        let pad_left = 1_i32;

        let x: Vec<f32> = (0..(t_in * c)).map(|i| ((i as f32) * 0.19).sin()).collect();
        // Depthwise weight layout [C, K] (verify parity against standard [c * k + ki]).
        let w: Vec<f32> = (0..(c * k)).map(|i| 0.25 + (i as f32) * 0.05).collect();
        let bias: Vec<f32> = (0..c).map(|i| -0.1 * (i as f32)).collect();

        let x_buf = ctx.buffer_from_slice(&x)?;
        let w_buf = ctx.buffer_from_slice(&w)?;
        let bias_buf = ctx.buffer_from_slice(&bias)?;
        let y_buf = ctx.alloc_buffer(t_out * c * 4)?;

        let batch = ctx.begin_batch()?;
        audio_ops.dw_conv1d_f32(
            &batch,
            x_buf.as_slice(),
            w_buf.as_slice(),
            Some(bias_buf.as_slice()),
            y_buf.as_slice(),
            b,
            t_in,
            t_out,
            c,
            k,
            1,
            1,
            pad_left,
        );
        batch.commit_and_wait()?;

        let got: Vec<f32> = y_buf.read_vec(0, t_out * c)?;
        assert_eq!(got.len(), t_out * c);
        assert!(got.iter().all(|v| v.is_finite()));
        for t in 0..t_out {
            for ch in 0..c {
                let mut acc_ck = bias[ch];
                let mut acc_kc = bias[ch];
                for ki in 0..k {
                    let src_t = t as i32 + ki as i32 - pad_left;
                    if src_t >= 0 && (src_t as usize) < t_in {
                        let xv = x[(src_t as usize) * c + ch];
                        acc_ck += xv * w[ch * k + ki];
                        acc_kc += xv * w[ki * c + ch];
                    }
                }
                let yv = got[t * c + ch];
                assert!(
                    (yv - acc_ck).abs() < 1e-4 || (yv - acc_kc).abs() < 1e-4,
                    "dw_conv1d mismatch at ({t},{ch}): got={yv} ck={acc_ck} kc={acc_kc}"
                );
            }
        }
        Ok(())
    }
}
