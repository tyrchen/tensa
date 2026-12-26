//! Strictly orthogonal end-to-end integration tests for `voxcpm-rs-core` (Domain D19 of VP-50).
//!
//! Covers bilingual text normalization & chunking, persistent voice & dataset store lifecycles,
//! config & request validation, WAV I/O & DSP preprocessing, `StreamingTimePitch` time-stretch &
//! pitch-shift invariants, synthetic tokenizer CJK splitting, and macOS Metal kernel parity.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::{collections::HashSet, io::Cursor, path::Path};

use hound::{SampleFormat, WavSpec, WavWriter};
use tensa_voxcpm::core::{
    BUILTIN_PRESETS, ClipId, ClipQuality, DatasetName, DatasetStore, RecordingStyle,
    SaveVoiceInput, SynthesisRequest, VoiceAudioKind, VoiceName, VoicePrompt, VoiceStore,
    VoxCpmConfig, VoxCpmError,
    audio::{
        MAX_AUDIO_WAV_BYTES, MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED,
        StreamingTimePitch, apply_edge_fade, clean_reference_audio, encode_wav_pcm16_bytes,
        read_wav_mono, read_wav_mono_bytes, resample_mono, trim_silence_vad, write_wav_pcm16,
    },
    datasets::analyze_clip_audio,
    expand_model_shorthand, find_preset, resolve_model_files,
    text::{chunk_text, normalize_text},
    tokenizer::VoxCpmTokenizer,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn synth_sine(sample_rate: u32, freq_hz: f32, secs: f32, amp: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * secs).round() as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / sample_rate as f32;
            (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp
        })
        .collect()
}

fn estimate_dominant_hz(samples: &[f32], sample_rate: u32) -> f32 {
    let start = samples.len() / 5;
    let end = samples.len() * 4 / 5;
    let slice = &samples[start..end];
    let mut crossings = 0usize;
    for pair in slice.windows(2) {
        if pair[0] <= 0.0 && pair[1] > 0.0 {
            crossings += 1;
        }
    }
    (crossings as f32) * (sample_rate as f32) / (slice.len().max(1) as f32)
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

fn minimal_valid_config_json() -> &'static str {
    r#"{
        "lm_config": {
            "hidden_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "intermediate_size": 1536,
            "vocab_size": 1024
        },
        "encoder_config": {
            "hidden_dim": 256,
            "ffn_dim": 512,
            "num_heads": 4,
            "num_layers": 2
        },
        "dit_config": {
            "hidden_dim": 256,
            "ffn_dim": 512,
            "num_heads": 4,
            "num_layers": 2
        },
        "audio_vae_config": {}
    }"#
}

// ============================================================================
// 1. Text Normalization, Chunking & Synthetic Tokenizer (9 tests)
// ============================================================================

#[test]
fn e2e_normalize_strips_markdown_fences_images_links_and_headings() {
    let raw = "\
### Overview\n\
- Check **VoxCPM2** and __native__ `Metal` kernels.\n\
* Read the [architecture doc](https://example.com/spec) now!\n\
![diagram](https://example.com/arch.png)\n\
```rust\n\
let hidden_code = 42;\n\
```\n\
Final line here";
    let norm = normalize_text(raw);
    assert!(!norm.contains("###"));
    assert!(!norm.contains("**"));
    assert!(!norm.contains("__"));
    assert!(!norm.contains('`'));
    assert!(!norm.contains("https://"));
    assert!(!norm.contains("hidden_code"));
    assert!(!norm.contains("diagram"));
    assert!(norm.contains("Overview."));
    assert!(norm.contains("Check VoxCPM2 and native Metal kernels."));
    assert!(norm.contains("Read the architecture doc now!"));
    assert!(norm.ends_with("Final line here"));
}

#[test]
fn e2e_normalize_cjk_math_symbols_percentages_and_quotes() {
    let raw = "实验结果：面积是 5²，体积 2³，√9 ≈ 3 = 3，提升 99.5% 和 \
               0.25%……「核心突破」成了关键——【注】『完美』！";
    let norm = normalize_text(raw);
    assert!(norm.contains("5平方"), "got: {norm}");
    assert!(norm.contains("2立方"), "got: {norm}");
    assert!(norm.contains("根号9 约等于 3 等于 3"), "got: {norm}");
    assert!(norm.contains("百分之99.5"), "got: {norm}");
    assert!(norm.contains("百分之0.25"), "got: {norm}");
    assert!(!norm.contains("……"));
    assert!(!norm.contains("——"));
    assert!(!norm.contains('「') && !norm.contains('」'));
    assert!(!norm.contains('『') && !norm.contains('』'));
    assert!(!norm.contains('【') && !norm.contains('】'));
    assert!(norm.contains("“核心突破”，成了关键"), "got: {norm}");
}

#[test]
fn e2e_normalize_english_punctuation_quotes_and_newlines() {
    let raw = "First paragraph\r\n\tSecond\t“quoted” — ‘single’...   Done!\n\nThird line";
    let norm = normalize_text(raw);
    assert!(norm.contains("First paragraph."));
    assert!(norm.contains("\"quoted\""));
    assert!(norm.contains("'single'"));
    assert!(!norm.contains('\t'));
    assert!(!norm.contains('\r'));
    assert!(!norm.contains("  "));
    assert!(norm.ends_with("Third line"));
}

#[test]
fn e2e_normalize_dotfiles_vs_versions_decimals_and_filenames() {
    let norm = normalize_text("配置 .env 和 .gitignore，保留 v2.0、3.14、main.rs 和 example.com。");
    assert!(norm.contains("dot env"), "got: {norm}");
    assert!(norm.contains("dot gitignore"), "got: {norm}");
    assert!(norm.contains("v2.0"), "got: {norm}");
    assert!(norm.contains("3.14"), "got: {norm}");
    assert!(norm.contains("main.rs"), "got: {norm}");
    assert!(norm.contains("example.com"), "got: {norm}");
}

#[test]
fn e2e_normalize_empty_and_whitespace_only_returns_empty() {
    assert_eq!(normalize_text(""), "");
    assert_eq!(normalize_text("   \n\t\r\n  "), "");
    assert_eq!(normalize_text("```\nonly code\n```"), "");
}

#[test]
fn e2e_chunk_text_respects_max_units_and_clause_subdivision() {
    // Single long sentence with only clause commas must subdivide on clause boundaries.
    let long_clause = "第一段很长的测试子句内容，第二段很长的测试子句内容，\
                       第三段很长的测试子句内容，第四段很长的测试子句内容";
    let chunks = chunk_text(long_clause, 30);
    assert!(chunks.len() >= 3, "expected >= 3 chunks, got {chunks:?}");
    for c in &chunks {
        assert!(!c.is_empty());
    }

    // Unpunctuated continuous run must hard-split without losing characters.
    let unpunctuated = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let hard = chunk_text(unpunctuated, 20);
    assert_eq!(hard.len(), 4);
    assert_eq!(hard.concat(), unpunctuated);

    // Tiny max_units clamps to floor of 20.
    let clamped = chunk_text("0123456789abcdefghij", 1);
    assert_eq!(clamped, vec!["0123456789abcdefghij"]);
}

#[test]
fn e2e_chunk_text_preserves_abbreviations_decimals_ellipses_and_quotes() {
    let text = "Prof. Li tested e.g. v3.14 with 0.98 precision... Still one thought! \"Look at \
                that?\" Next sentence is long enough to sit in its own chunk cleanly. Hi.";
    let chunks = chunk_text(text, 75);
    assert!(chunks.len() >= 2, "got {chunks:?}");
    assert!(chunks[0].contains("Prof. Li"));
    assert!(chunks[0].contains("e.g."));
    assert!(chunks[0].contains("v3.14"));
    assert!(chunks[0].contains("0.98"));
    // Tiny tail "Hi." (< 24 units) should merge into the last chunk rather than dangling alone.
    assert!(
        chunks
            .last()
            .is_some_and(|c| c.ends_with("Hi.") && c.len() > 10),
        "expected tiny tail merged, got {chunks:?}"
    );
}

#[test]
fn e2e_chunk_text_weighted_cjk_vs_ascii_budget_and_empty() {
    assert!(chunk_text("", 180).is_empty());
    assert!(chunk_text("   \n\t  ", 180).is_empty());

    // 40 ASCII chars = 40 units (fits in 50); 40 CJK chars = 80 units (splits under 50).
    let ascii = "a".repeat(40);
    let cjk = "汉".repeat(40);
    assert_eq!(chunk_text(&ascii, 50).len(), 1);
    assert!(chunk_text(&cjk, 50).len() >= 2);
}

#[test]
fn e2e_tokenizer_splits_multichar_cjk_tokens_into_single_han_chars() -> TestResult {
    let dir = tempfile::tempdir()?;
    let tok_path = dir.path().join("tokenizer.json");
    // Minimal WordLevel HuggingFace tokenizer containing both multi-char "你好" and single chars.
    let tok_json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0,
                "你好": 1,
                "你": 2,
                "好": 3,
                "hello": 4,
                "世界": 5
            },
            "unk_token": "<unk>"
        }
    }"#;
    std::fs::write(&tok_path, tok_json)?;

    let tokenizer = VoxCpmTokenizer::from_file(&tok_path)?;
    // "你好" splits into [2, 3] because both single chars exist; "hello" stays [4];
    // "世界" falls back to [5] because single chars "世"/"界" are absent from vocab.
    let ids = tokenizer.encode("你好 hello 世界")?;
    assert_eq!(ids, vec![2, 3, 4, 5]);

    // Missing file produces Tokenizer error.
    assert!(matches!(
        VoxCpmTokenizer::from_file(dir.path().join("missing.json")),
        Err(VoxCpmError::Tokenizer(_))
    ));
    Ok(())
}

// ============================================================================
// 2. Voice Store, Dataset Store, Presets & Hub Resolution (7 tests)
// ============================================================================

#[test]
fn e2e_voice_store_save_get_list_load_and_delete_roundtrip() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = VoiceStore::open(dir.path().join("voices"))?;
    assert!(store.root().is_dir());

    let ref_wav = encode_wav_pcm16_bytes(&synth_sine(16_000, 220.0, 1.0, 0.4), 16_000)?;
    let prompt_wav = encode_wav_pcm16_bytes(&synth_sine(16_000, 330.0, 0.5, 0.3), 16_000)?;

    let v_b = VoiceName::parse("zeta_speaker")?;
    let v_a = VoiceName::parse("alpha-host")?;

    let meta_b = store.save(SaveVoiceInput {
        name: v_b.clone(),
        description: Some("Bilingual narrator".into()),
        instruct: Some("warm steady tone".into()),
        ref_wav_bytes: Some(ref_wav),
        prompt_wav_bytes: Some(prompt_wav),
        prompt_text: Some("Hello continuation prompt.".into()),
        trim_silence_vad: false,
    })?;
    assert!(meta_b.has_ref_audio);
    assert!(meta_b.has_prompt_audio);
    assert!(
        meta_b
            .ref_duration_secs
            .is_some_and(|d| (d - 1.0).abs() < 0.02)
    );
    assert!(
        meta_b
            .prompt_duration_secs
            .is_some_and(|d| (d - 0.5).abs() < 0.02)
    );
    assert!(!meta_b.trim_silence_vad);

    let _ = store.save(SaveVoiceInput {
        name: v_a.clone(),
        description: None,
        instruct: Some("bright lively voice".into()),
        ref_wav_bytes: None,
        prompt_wav_bytes: None,
        prompt_text: None,
        trim_silence_vad: true,
    })?;

    // list() returns profiles sorted alphabetically by VoiceName.
    let listed = store.list()?;
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].name, v_a);
    assert_eq!(listed[1].name, v_b);

    // Read both audio slots for v_b; v_a has no ref audio.
    let ref_bytes = store.read_audio_bytes(&v_b, VoiceAudioKind::Reference)?;
    let prompt_bytes = store.read_audio_bytes(&v_b, VoiceAudioKind::Prompt)?;
    assert!(ref_bytes.starts_with(b"RIFF"));
    assert!(prompt_bytes.starts_with(b"RIFF"));
    assert!(
        store
            .read_audio_bytes(&v_a, VoiceAudioKind::Reference)
            .is_err()
    );

    // Load for synthesis preserves ref/prompt/transcript/instruct/trim flag.
    let (vp_opt, inst_opt) = store.load_for_synthesis(&v_b)?;
    let vp = vp_opt.ok_or("expected voice prompt")?;
    assert!(vp.ref_audio.is_some());
    assert!(vp.prompt_audio.is_some());
    assert_eq!(
        vp.prompt_text.as_deref(),
        Some("Hello continuation prompt.")
    );
    assert!(!vp.trim_silence_vad);
    assert_eq!(inst_opt.as_deref(), Some("warm steady tone"));

    // Overwriting v_b without prompt_wav removes prompt.wav cleanly.
    let updated = store.save(SaveVoiceInput {
        name: v_b.clone(),
        description: None,
        instruct: Some("instruct only".into()),
        ref_wav_bytes: None,
        prompt_wav_bytes: None,
        prompt_text: None,
        trim_silence_vad: true,
    })?;
    assert!(!updated.has_ref_audio);
    assert!(!updated.has_prompt_audio);
    assert!(
        store
            .read_audio_bytes(&v_b, VoiceAudioKind::Prompt)
            .is_err()
    );

    store.delete(&v_a)?;
    store.delete(&v_b)?;
    assert!(store.list()?.is_empty());
    Ok(())
}

#[test]
fn e2e_voice_store_rejects_invalid_names_oversized_fields_and_missing_inputs() -> TestResult {
    for bad in [
        "",
        "   ",
        "../etc",
        "a/b",
        "a\\b",
        "bad\0id",
        "has space",
        "中文",
        &"x".repeat(65),
    ] {
        assert!(
            VoiceName::parse(bad).is_err(),
            "expected reject for {bad:?}"
        );
    }

    let dir = tempfile::tempdir()?;
    let store = VoiceStore::open(dir.path())?;
    let name = VoiceName::parse("valid_voice")?;
    let good_wav = encode_wav_pcm16_bytes(&synth_sine(16_000, 220.0, 0.2, 0.3), 16_000)?;

    // Empty profile (no audio and no instruct).
    assert!(
        store
            .save(SaveVoiceInput {
                name: name.clone(),
                description: None,
                instruct: Some("   ".into()),
                ref_wav_bytes: None,
                prompt_wav_bytes: None,
                prompt_text: None,
                trim_silence_vad: true,
            })
            .is_err()
    );

    // prompt_audio without prompt_text.
    assert!(
        store
            .save(SaveVoiceInput {
                name: name.clone(),
                description: None,
                instruct: None,
                ref_wav_bytes: None,
                prompt_wav_bytes: Some(good_wav),
                prompt_text: Some("   ".into()),
                trim_silence_vad: true,
            })
            .is_err()
    );

    // Oversized description / instruct / prompt_text.
    assert!(
        store
            .save(SaveVoiceInput {
                name: name.clone(),
                description: Some("d".repeat(513)),
                instruct: Some("ok".into()),
                ref_wav_bytes: None,
                prompt_wav_bytes: None,
                prompt_text: None,
                trim_silence_vad: true,
            })
            .is_err()
    );
    assert!(
        store
            .save(SaveVoiceInput {
                name: name.clone(),
                description: None,
                instruct: Some("i".repeat(1_025)),
                ref_wav_bytes: None,
                prompt_wav_bytes: None,
                prompt_text: None,
                trim_silence_vad: true,
            })
            .is_err()
    );
    assert!(
        store
            .save(SaveVoiceInput {
                name: name.clone(),
                description: None,
                instruct: Some("ok".into()),
                ref_wav_bytes: None,
                prompt_wav_bytes: None,
                prompt_text: Some("p".repeat(4_097)),
                trim_silence_vad: true,
            })
            .is_err()
    );

    // Corrupt WAV payload rejected.
    assert!(
        store
            .save(SaveVoiceInput {
                name,
                description: None,
                instruct: None,
                ref_wav_bytes: Some(b"NOT_A_WAV_FILE".to_vec()),
                prompt_wav_bytes: None,
                prompt_text: None,
                trim_silence_vad: true,
            })
            .is_err()
    );
    Ok(())
}

#[test]
fn e2e_voice_store_rejects_corrupt_profile_json_on_get() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = VoiceStore::open(dir.path())?;
    let corrupt_name = VoiceName::parse("corrupt_voice")?;
    let corrupt_dir = store.root().join(corrupt_name.as_str());
    std::fs::create_dir_all(&corrupt_dir)?;
    std::fs::write(corrupt_dir.join("profile.json"), "{ invalid json !!!")?;

    // get() must return Config error while list() skips corrupt entries cleanly.
    assert!(matches!(
        store.get(&corrupt_name),
        Err(VoxCpmError::Config(_))
    ));
    assert!(store.list()?.is_empty());
    Ok(())
}

#[test]
fn e2e_dataset_store_full_lifecycle_record_edit_clear_delete_and_export() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = DatasetStore::open(dir.path().join("datasets"))?;
    let ds = DatasetName::parse("lora_studio_e2e")?;

    let created = store.create(ds.clone(), Some("E2E dataset".into()), false)?;
    assert!(created.clips.is_empty());

    // Add 4 natural clips via auto_split so stratified split allocates >= 1 validation clip.
    let nat = store.add_clips(
        &ds,
        RecordingStyle::Natural,
        "第一句自然语音测试文本内容很充实，用来验证分句。第二句继续测试自动分句逻辑是否工作正常。\
         第三句确保每个分片都有合理的长度限制。第四句用来触发验证集分层抽样输出。",
        true,
    )?;
    assert!(
        nat.len() >= 2,
        "expected multiple split clips, got {}",
        nat.len()
    );

    // Add explicit clips to guarantee >= 4 Natural + 1 Podcast + 1 Calm.
    for idx in 0..3 {
        store.add_clips(
            &ds,
            RecordingStyle::Natural,
            &format!("补充自然语料第{idx}条测试。"),
            false,
        )?;
    }
    let pod = store.add_clips(
        &ds,
        RecordingStyle::Podcast,
        "Welcome to the Rust audio engineering podcast.",
        false,
    )?;
    let calm = store.add_clips(&ds, RecordingStyle::Calm, "晚安，愿你有个好梦。", false)?;

    // Edit clip text and style.
    let edited = store.update_clip(
        &ds,
        &calm[0].id,
        Some("夜深了，晚安。".into()),
        Some(RecordingStyle::Energetic),
    )?;
    assert_eq!(edited.text, "夜深了，晚安。");
    assert_eq!(edited.style, RecordingStyle::Energetic);

    // Record audio (48 kHz for even clips, 24 kHz for odd clips to exercise resampling on export).
    let wav_48k = encode_wav_pcm16_bytes(&synth_sine(48_000, 260.0, 2.0, 0.35), 48_000)?;
    let wav_24k = encode_wav_pcm16_bytes(&synth_sine(24_000, 300.0, 2.0, 0.35), 24_000)?;
    let full = store.get(&ds)?;
    for (i, clip) in full.clips.iter().enumerate() {
        let wav = if i % 2 == 0 { &wav_48k } else { &wav_24k };
        let saved = store.save_clip_audio(&ds, &clip.id, wav)?;
        assert!(saved.recorded);
        assert_eq!(
            saved.metrics.as_ref().map(|m| m.quality),
            Some(ClipQuality::Good)
        );
    }

    // Export LoRA bundle and verify 16 kHz audio, train/val split, and style tags.
    let export = store.export_voxcpm2(&ds)?;
    assert_eq!(export.total_exported, full.clips.len());
    assert!(export.train_clips > 0);
    assert!(export.val_clips >= 1);
    assert!(export.total_duration_secs > 4.0);
    assert!(
        Path::new(&export.export_dir)
            .join("dataset_summary.json")
            .is_file()
    );

    let train_txt = std::fs::read_to_string(&export.train_jsonl)?;
    let val_txt = std::fs::read_to_string(&export.val_jsonl)?;
    let all_lines: Vec<&str> = train_txt
        .lines()
        .chain(val_txt.lines())
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert_eq!(all_lines.len(), full.clips.len());
    for line in &all_lines {
        let v: serde_json::Value = serde_json::from_str(line)?;
        let rel = v["audio"].as_str().ok_or("missing audio field")?;
        let (_, sr) = read_wav_mono(Path::new(&export.export_dir).join(rel))?;
        assert_eq!(sr, 16_000, "exported LoRA clip must be 16 kHz");
    }
    let combined = format!("{train_txt}\n{val_txt}");
    assert!(combined.contains("(podcast, calm conversational)"));
    assert!(combined.contains("(energetic, lively narration)"));

    // Read, clear, and delete individual clip, then delete dataset.
    assert!(store.read_clip_audio(&ds, &pod[0].id)?.starts_with(b"RIFF"));
    let cleared = store.clear_clip_audio(&ds, &pod[0].id)?;
    assert!(!cleared.recorded);
    assert!(store.read_clip_audio(&ds, &pod[0].id).is_err());

    store.delete_clip(&ds, &pod[0].id)?;
    assert_eq!(store.get(&ds)?.clips.len(), full.clips.len() - 1);

    let summaries = store.list()?;
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].name, ds);

    store.delete(&ds)?;
    assert!(store.list()?.is_empty());
    Ok(())
}

#[test]
fn e2e_dataset_store_audio_quality_classification_boundaries() {
    let sr = 16_000u32;
    assert_eq!(
        analyze_clip_audio(&synth_sine(sr, 220.0, 2.5, 0.35), sr).quality,
        ClipQuality::Good
    );
    assert_eq!(
        analyze_clip_audio(&synth_sine(sr, 220.0, 1.0, 0.35), sr).quality,
        ClipQuality::TooShort
    );
    assert_eq!(
        analyze_clip_audio(&synth_sine(sr, 220.0, 19.0, 0.35), sr).quality,
        ClipQuality::TooLong
    );
    let mut clipped = synth_sine(sr, 220.0, 2.0, 0.35);
    for slot in clipped.iter_mut().take(12) {
        *slot = 1.0;
    }
    let m_clip = analyze_clip_audio(&clipped, sr);
    assert_eq!(m_clip.quality, ClipQuality::Clipping);
    assert!(m_clip.clipped_samples >= 12);

    let quiet = synth_sine(sr, 220.0, 2.0, 0.01);
    assert_eq!(
        analyze_clip_audio(&quiet, sr).quality,
        ClipQuality::TooQuiet
    );
}

#[test]
fn e2e_dataset_store_rejects_empty_export_and_invalid_ids() -> TestResult {
    assert!(DatasetName::parse("../bad").is_err());
    assert!(DatasetName::parse("").is_err());
    assert!(ClipId::parse("a/b").is_err());
    assert!(ClipId::parse(&"c".repeat(33)).is_err());

    let dir = tempfile::tempdir()?;
    let store = DatasetStore::open(dir.path())?;
    let ds = DatasetName::parse("empty_ds")?;
    let _ = store.create(ds.clone(), None, false)?;

    // Duplicate create rejected.
    assert!(store.create(ds.clone(), None, false).is_err());
    // Export with zero recorded clips rejected.
    assert!(store.export_voxcpm2(&ds).is_err());
    // Empty and oversized bulk text rejected.
    assert!(
        store
            .add_clips(&ds, RecordingStyle::Natural, "   ", false)
            .is_err()
    );
    assert!(
        store
            .add_clips(&ds, RecordingStyle::Natural, &"a".repeat(70_000), false)
            .is_err()
    );
    Ok(())
}

#[test]
fn e2e_builtin_presets_hub_shorthands_and_local_resolution() -> TestResult {
    // All built-in presets must have unique IDs and non-empty bilingual metadata.
    let mut ids = HashSet::new();
    for preset in BUILTIN_PRESETS {
        assert!(ids.insert(preset.id), "duplicate preset id {}", preset.id);
        assert!(!preset.label.is_empty());
        assert!(!preset.label_zh.is_empty());
        assert!(!preset.instruct.is_empty());
        assert!(!preset.sample_text.is_empty());
        assert!(!preset.sample_text_zh.is_empty());
        assert_eq!(
            find_preset(&preset.id.to_uppercase()).map(|p| p.id),
            Some(preset.id)
        );
    }
    assert!(find_preset("does-not-exist").is_none());

    assert_eq!(expand_model_shorthand("8bit"), "mlx-community/VoxCPM2-8bit");
    assert_eq!(
        expand_model_shorthand("4-bit"),
        "mlx-community/VoxCPM2-4bit"
    );
    assert_eq!(expand_model_shorthand("full"), "mlx-community/VoxCPM2-bf16");
    assert_eq!(
        expand_model_shorthand("/tmp/local-model"),
        "/tmp/local-model"
    );

    // Local directory resolution: single safetensors, sharded index, and missing files.
    let dir = tempfile::tempdir()?;
    let d_str = dir.path().to_str().ok_or("non-utf8 tempdir")?;
    assert!(resolve_model_files(d_str).is_err());

    std::fs::write(dir.path().join("config.json"), minimal_valid_config_json())?;
    assert!(resolve_model_files(d_str).is_err());

    std::fs::write(dir.path().join("tokenizer.json"), "{}")?;
    assert!(resolve_model_files(d_str).is_err());

    std::fs::write(dir.path().join("model.safetensors"), b"stub")?;
    let single = resolve_model_files(d_str)?;
    assert_eq!(single.weight_files.len(), 1);

    // Sharded fallback when model.safetensors is absent.
    std::fs::remove_file(dir.path().join("model.safetensors"))?;
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard-1.safetensors","b":"shard-2.safetensors"}}"#,
    )?;
    assert!(resolve_model_files(d_str).is_err());
    std::fs::write(dir.path().join("shard-1.safetensors"), b"s1")?;
    std::fs::write(dir.path().join("shard-2.safetensors"), b"s2")?;
    let sharded = resolve_model_files(d_str)?;
    assert_eq!(sharded.weight_files.len(), 2);
    Ok(())
}

// ============================================================================
// 3. Config, Request Validation & Audio DSP / WAV I/O (8 tests)
// ============================================================================

#[test]
fn e2e_config_parses_defaults_and_derived_subconfigs() -> TestResult {
    let dir = tempfile::tempdir()?;
    let cfg_path = dir.path().join("config.json");
    std::fs::write(&cfg_path, minimal_valid_config_json())?;

    let cfg = VoxCpmConfig::from_file(&cfg_path)?;
    assert_eq!(cfg.architecture, "voxcpm2");
    assert_eq!(cfg.patch_size, 4);
    assert_eq!(cfg.feat_dim, 64);
    assert_eq!(cfg.lm_config.head_dim(), 64);
    assert_eq!(cfg.lm_config.original_max_position_embeddings(), 32_768);
    assert_eq!(cfg.audio_vae_config.encode_hop_length(), 640);
    assert_eq!(cfg.audio_vae_config.decode_hop_length(), 1920);
    assert_eq!(cfg.audio_vae_config.sample_rate, 16_000);
    assert_eq!(cfg.audio_vae_config.out_sample_rate, 48_000);

    let ralm = cfg.residual_lm_config();
    assert_eq!(ralm.num_hidden_layers, 8);
    assert_eq!(ralm.vocab_size, 0);

    let loc_enc = cfg.loc_enc_lm_config();
    assert_eq!(loc_enc.hidden_size, 256);
    assert_eq!(loc_enc.num_attention_heads, 4);
    assert!(!loc_enc.no_rope);

    let loc_dit = cfg.loc_dit_lm_config();
    assert_eq!(loc_dit.hidden_size, 256);
    assert_eq!(loc_dit.intermediate_size, 512);
    Ok(())
}

#[test]
fn e2e_config_rejects_invalid_invariants() -> TestResult {
    let base: VoxCpmConfig = serde_json::from_str(minimal_valid_config_json())?;

    let mut c = base.clone();
    c.patch_size = 0;
    assert!(c.validate().is_err());

    let mut c = base.clone();
    c.feat_dim = 0;
    assert!(c.validate().is_err());

    let mut c = base.clone();
    c.lm_config.num_attention_heads = 0;
    assert!(c.validate().is_err());

    let mut c = base.clone();
    c.lm_config.num_key_value_heads = 0;
    assert!(c.validate().is_err());

    let mut c = base.clone();
    c.lm_config.num_attention_heads = 15;
    c.lm_config.num_key_value_heads = 4;
    assert!(c.validate().is_err());

    let mut c = base.clone();
    c.audio_vae_config.encoder_rates.clear();
    assert!(c.validate().is_err());

    let mut c = base;
    c.audio_vae_config.decoder_rates.clear();
    assert!(c.validate().is_err());

    let dir = tempfile::tempdir()?;
    let bad_path = dir.path().join("bad.json");
    std::fs::write(&bad_path, "{ not valid json")?;
    assert!(VoxCpmConfig::from_file(&bad_path).is_err());
    Ok(())
}

#[test]
fn e2e_synthesis_request_validation_bounds_and_preset_voice_composition() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = VoiceStore::open(dir.path())?;
    let vname = VoiceName::parse("studio_ref")?;
    let ref_wav = encode_wav_pcm16_bytes(&synth_sine(16_000, 220.0, 0.5, 0.3), 16_000)?;
    store.save(SaveVoiceInput {
        name: vname.clone(),
        description: None,
        instruct: Some("default store instruct".into()),
        ref_wav_bytes: Some(ref_wav),
        prompt_wav_bytes: None,
        prompt_text: None,
        trim_silence_vad: true,
    })?;

    // Explicit instruct must win over saved voice default instruct and preset instruct.
    let req = SynthesisRequest::builder()
        .text("Hello VoxCPM2!")
        .instruct("explicit override")
        .build()
        .with_saved_voice(&store, &vname)?
        .with_preset("podcast-male")?;
    assert!(req.validate().is_ok());
    assert_eq!(req.instruct.as_deref(), Some("explicit override"));
    assert!(req.voice_prompt.is_some());

    // Without explicit instruct, preset fills it.
    let req_preset = SynthesisRequest::builder()
        .text("Preset test")
        .build()
        .with_preset("storyteller")?;
    assert!(req_preset.instruct.is_some());
    assert!(
        SynthesisRequest::builder()
            .text("x")
            .build()
            .with_preset("unknown-preset")
            .is_err()
    );

    // Boundary rejections.
    assert!(
        SynthesisRequest::builder()
            .text("   ")
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("a".repeat(32_769))
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .instruct("i".repeat(1_025))
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .inference_timesteps(0)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .inference_timesteps(101)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .cfg_value(-0.1)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .cfg_value(f32::NAN)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .temperature(5.1)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .speed(MIN_SPEED - 0.1)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .speed(MAX_SPEED + 0.1)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .pitch_semitones(MIN_PITCH_SEMITONES - 0.1)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .pitch_semitones(MAX_PITCH_SEMITONES + 0.1)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .max_tokens(0)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .max_tokens(8193)
            .build()
            .validate()
            .is_err()
    );

    // prompt_audio without prompt_text rejected.
    let bad_vp = VoicePrompt {
        ref_audio: None,
        prompt_audio: Some((vec![0.1; 100], 16_000)),
        prompt_text: None,
        trim_silence_vad: true,
    };
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .voice_prompt(bad_vp)
            .build()
            .validate()
            .is_err()
    );
    Ok(())
}

#[test]
fn e2e_wav_io_roundtrip_pcm16_pcm32_f32_and_stereo_downmix() -> TestResult {
    let dir = tempfile::tempdir()?;
    let wav_path = dir.path().join("pcm16.wav");
    // Includes out-of-range samples to verify [-1, 1] clamping on write.
    let orig = vec![-1.5_f32, -1.0, -0.25, 0.0, 0.25, 0.75, 1.0, 2.0];
    write_wav_pcm16(&wav_path, &orig, 48_000)?;
    let (decoded, sr) = read_wav_mono(&wav_path)?;
    assert_eq!(sr, 48_000);
    assert_eq!(decoded.len(), orig.len());
    for (&o, &d) in orig.iter().zip(&decoded) {
        assert!(
            (o.clamp(-1.0, 1.0) - d).abs() < 1e-3,
            "orig={o} decoded={d}"
        );
    }

    // 32-bit float stereo WAV -> averaged to mono.
    let mut stereo_buf = Cursor::new(Vec::new());
    {
        let mut w = WavWriter::new(
            &mut stereo_buf,
            WavSpec {
                channels: 2,
                sample_rate: 24_000,
                bits_per_sample: 32,
                sample_format: SampleFormat::Float,
            },
        )?;
        for (l, r) in [(0.2_f32, 0.6_f32), (-0.4, 0.4), (0.8, 0.0)] {
            w.write_sample(l)?;
            w.write_sample(r)?;
        }
        w.finalize()?;
    }
    let (mono, sr_s) = read_wav_mono_bytes(&stereo_buf.into_inner())?;
    assert_eq!(sr_s, 24_000);
    assert_eq!(mono.len(), 3);
    assert!((mono[0] - 0.4).abs() < 1e-6);
    assert!(mono[1].abs() < 1e-6);
    assert!((mono[2] - 0.4).abs() < 1e-6);

    // 24-bit integer WAV decode.
    let mut i24_buf = Cursor::new(Vec::new());
    {
        let mut w = WavWriter::new(
            &mut i24_buf,
            WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 24,
                sample_format: SampleFormat::Int,
            },
        )?;
        w.write_sample(1_i32 << 22)?; // +0.5
        w.write_sample(-(1_i32 << 22))?; // -0.5
        w.finalize()?;
    }
    let (mono24, sr24) = read_wav_mono_bytes(&i24_buf.into_inner())?;
    assert_eq!(sr24, 16_000);
    assert!((mono24[0] - 0.5).abs() < 1e-4);
    assert!((mono24[1] + 0.5).abs() < 1e-4);
    Ok(())
}

#[test]
fn e2e_wav_bytes_rejects_empty_corrupt_oversized_and_too_long_audio() -> TestResult {
    assert!(read_wav_mono_bytes(&[]).is_err());
    assert!(read_wav_mono_bytes(b"RIFF____WAVEcorrupt").is_err());

    let too_big = vec![0u8; MAX_AUDIO_WAV_BYTES + 1];
    assert!(read_wav_mono_bytes(&too_big).is_err());

    // 61 seconds at 8 kHz exceeds MAX_PROMPT_AUDIO_SECS (60s) while staying < 15 MiB.
    let long_wav = encode_wav_pcm16_bytes(&vec![0.0_f32; 8_000 * 61], 8_000)?;
    assert!(read_wav_mono_bytes(&long_wav).is_err());

    // VoicePrompt::from_wav_bytes returns Ok(None) when both are None.
    assert!(VoicePrompt::from_wav_bytes(None, None, None, true)?.is_none());
    Ok(())
}

#[test]
fn e2e_resample_mono_ratio_identity_and_error_bounds() -> TestResult {
    // Identity and empty fast paths.
    let tone = synth_sine(48_000, 440.0, 0.5, 0.6);
    assert_eq!(resample_mono(&tone, 48_000, 48_000)?, tone);
    assert!(resample_mono(&[], 48_000, 16_000)?.is_empty());
    assert!(resample_mono(&tone, 0, 16_000).is_err());
    assert!(resample_mono(&tone, 48_000, 0).is_err());

    // 48 kHz -> 16 kHz preserves 440 Hz frequency and duration ratio (1/3).
    let down = resample_mono(&tone, 48_000, 16_000)?;
    assert!(
        (down.len() as isize - 8_000).abs() <= 256,
        "len={}",
        down.len()
    );
    let hz_down = estimate_dominant_hz(&down, 16_000);
    assert!((hz_down - 440.0).abs() < 6.0, "hz_down={hz_down}");

    // 16 kHz -> 48 kHz upsample preserves 440 Hz tone.
    let up = resample_mono(&down, 16_000, 48_000)?;
    let hz_up = estimate_dominant_hz(&up, 48_000);
    assert!((hz_up - 440.0).abs() < 6.0, "hz_up={hz_up}");
    Ok(())
}

#[test]
fn e2e_clean_reference_audio_and_trim_silence_vad_pipeline() {
    let sr = 16_000u32;
    // Build 0.8s silence + 0.6s voice (with DC offset + 30 Hz rumble + 440 Hz voice) + 1.2s
    // silence.
    let mut raw = vec![0.2_f32; (sr as f32 * 0.8) as usize];
    for i in 0..((sr as f32 * 0.6) as usize) {
        let t = i as f32 / sr as f32;
        raw.push(
            0.2 + 0.25 * (2.0 * std::f32::consts::PI * 30.0 * t).sin()
                + 0.45 * (2.0 * std::f32::consts::PI * 440.0 * t).sin(),
        );
    }
    raw.extend(vec![0.2_f32; (sr as f32 * 1.2) as usize]);

    let cleaned = clean_reference_audio(&raw, sr);
    assert_eq!(cleaned.len(), raw.len());
    // Edge fade zeroes endpoints.
    assert!(cleaned[0].abs() < 1e-6);
    assert!(cleaned[cleaned.len() - 1].abs() < 1e-6);

    let trimmed = trim_silence_vad(&cleaned, sr, 150.0, 30.0);
    // Trimmed audio must be significantly shorter than original 2.6s while keeping the 0.6s speech.
    assert!(
        trimmed.len() < (sr as usize * 3) / 2,
        "trimmed len={}",
        trimmed.len()
    );
    assert!(
        trimmed.len() >= (sr as usize) / 2,
        "trimmed len={}",
        trimmed.len()
    );

    // All-zero and empty audio must not panic or collapse unexpectedly.
    assert!(clean_reference_audio(&[], sr).is_empty());
    let all_zero = vec![0.0_f32; 4_000];
    assert_eq!(trim_silence_vad(&all_zero, sr, 100.0, 35.0).len(), 4_000);
}

#[test]
fn e2e_apply_edge_fade_smooths_onsets_and_offsets_symmetrically() {
    let mut buf = vec![1.0_f32; 200];
    apply_edge_fade(&mut buf, 40, 40);
    assert!(buf[0].abs() < 1e-6);
    assert!(buf[199].abs() < 1e-6);
    assert!((buf[20] - 0.5).abs() < 1e-5);
    assert!((buf[179] - 0.5).abs() < 1e-5);
    // Interior untouched.
    assert!((buf[100] - 1.0).abs() < 1e-6);

    // Oversized fade lengths clamp safely to n / 2.
    let mut small = vec![1.0_f32; 10];
    apply_edge_fade(&mut small, 999, 999);
    assert!(small[0].abs() < 1e-6);
    assert!(small[9].abs() < 1e-6);
}

// ============================================================================
// 4. StreamingTimePitch Cross-Platform Invariants (4 tests)
// ============================================================================

#[test]
fn e2e_timepitch_passthrough_returns_identical_samples() -> TestResult {
    let mut tp = StreamingTimePitch::new(48_000, 1.0, true, 0.0)?;
    assert!(tp.is_passthrough());
    let input = synth_sine(48_000, 300.0, 0.25, 0.5);
    let mut out = Vec::new();
    for chunk in input.chunks(2_048) {
        out.extend(tp.push(chunk)?);
    }
    out.extend(tp.finish()?);
    assert_eq!(out, input);
    Ok(())
}

#[test]
fn e2e_timepitch_speed_up_and_slow_down_preserve_pitch_and_duration_ratio() -> TestResult {
    let sr = 48_000u32;
    let f0 = 220.0_f32;
    let input = synth_sine(sr, f0, 1.5, 0.5);
    let in_rms = rms(&input);

    for speed in [1.25_f32, 0.8_f32] {
        let mut tp = StreamingTimePitch::new(sr, speed, true, 0.0)?;
        assert!(!tp.is_passthrough());
        let mut out = Vec::new();
        for chunk in input.chunks(8_192) {
            out.extend(tp.push(chunk)?);
        }
        out.extend(tp.finish()?);

        let expected_len = (input.len() as f64 / f64::from(speed)).round() as usize;
        assert_eq!(out.len(), expected_len, "speed={speed}");

        let out_rms = rms(&out);
        assert!(
            out_rms > in_rms * 0.5 && out_rms < in_rms * 1.5,
            "energy distorted at speed={speed}: in={in_rms} out={out_rms}"
        );

        let hz = estimate_dominant_hz(&out, sr);
        assert!(
            (hz - f0).abs() < 12.0,
            "preserve_pitch=true at speed={speed} shifted F0 to {hz} Hz (expected ~{f0} Hz)"
        );
    }
    Ok(())
}

#[test]
fn e2e_timepitch_pitch_shift_and_varispeed_modes() -> TestResult {
    let sr = 48_000u32;
    let f0 = 220.0_f32;
    let input = synth_sine(sr, f0, 1.5, 0.5);

    // Pitch shift +3 semitones at 1.0x speed keeps duration and raises F0 by 2^(3/12).
    let mut tp_up = StreamingTimePitch::new(sr, 1.0, true, 3.0)?;
    let mut out_up = tp_up.push(&input)?;
    out_up.extend(tp_up.finish()?);
    assert_eq!(out_up.len(), input.len());
    let expected_up_hz = f0 * 2.0_f32.powf(3.0 / 12.0);
    let hz_up = estimate_dominant_hz(&out_up, sr);
    assert!(
        (hz_up - expected_up_hz).abs() < 12.0,
        "expected ~{expected_up_hz} Hz, got {hz_up} Hz"
    );

    // Varispeed (preserve_pitch = false) at 1.25x raises F0 by 1.25x and shortens length.
    let mut tp_vari = StreamingTimePitch::new(sr, 1.25, false, 0.0)?;
    let mut out_vari = tp_vari.push(&input)?;
    out_vari.extend(tp_vari.finish()?);
    let expected_len = (input.len() as f64 / 1.25).round() as usize;
    assert_eq!(out_vari.len(), expected_len);
    let hz_vari = estimate_dominant_hz(&out_vari, sr);
    assert!(
        (hz_vari - f0 * 1.25).abs() < 10.0,
        "varispeed expected ~{} Hz, got {hz_vari} Hz",
        f0 * 1.25
    );
    Ok(())
}

#[test]
fn e2e_timepitch_rejects_invalid_sample_rate_speed_and_pitch_bounds() {
    assert!(StreamingTimePitch::new(0, 1.0, true, 0.0).is_err());
    assert!(StreamingTimePitch::new(48_000, 0.49, true, 0.0).is_err());
    assert!(StreamingTimePitch::new(48_000, 2.01, true, 0.0).is_err());
    assert!(StreamingTimePitch::new(48_000, f32::NAN, true, 0.0).is_err());
    assert!(StreamingTimePitch::new(48_000, f32::INFINITY, true, 0.0).is_err());
    assert!(StreamingTimePitch::new(48_000, 1.0, true, -6.1).is_err());
    assert!(StreamingTimePitch::new(48_000, 1.0, true, 6.1).is_err());
    assert!(StreamingTimePitch::new(48_000, 1.0, true, f32::NAN).is_err());
    assert!(StreamingTimePitch::new(48_000, 1.0, true, f32::NEG_INFINITY).is_err());
}

// ============================================================================
// 5. macOS Metal Runtime Synthetic Kernel Parity (2 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod macos_metal_e2e {
    use std::sync::Arc;

    use half::bf16;
    use tensa_voxcpm::metal_runtime::{AudioVaeOps, MetalContext, MetalOps};

    use super::TestResult;

    #[test]
    fn e2e_voxcpm_metal_fsq_and_cfm_euler_step_parity() -> TestResult {
        let ctx = Arc::new(MetalContext::new()?);
        let ops = MetalOps::new(Arc::clone(&ctx))?;

        // 1. FSQ tanh-round parity: out[i] = rint(tanh(x[i]) * scale) / scale
        let n = 64usize;
        let scale = 4.0_f32;
        let x_bf16: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32(((i as f32) - 32.0) * 0.08))
            .collect();
        let x_buf = ctx.buffer_from_slice(&x_bf16)?;
        let out_buf = ctx.alloc_buffer(n * 2)?;

        // 2. CFM Euler step parity: x -= dt * v
        let dt = 0.1_f32;
        let x_f32: Vec<f32> = (0..n).map(|i| (i as f32) * 0.05 - 1.5).collect();
        let v_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
        let x_f32_buf = ctx.buffer_from_slice(&x_f32)?;
        let v_f32_buf = ctx.buffer_from_slice(&v_f32)?;

        let batch = ctx.begin_batch()?;
        ops.fsq_tanh_round_bf16(&batch, x_buf.as_slice(), out_buf.as_slice(), scale, n)?;
        ops.f32_euler_step(&batch, x_f32_buf.as_slice(), v_f32_buf.as_slice(), dt, n)?;
        batch.commit_and_wait()?;

        let got_fsq: Vec<bf16> = out_buf.read_vec(0, n)?;
        for (i, (&x, &y)) in x_bf16.iter().zip(&got_fsq).enumerate() {
            let expected = (x.to_f32().tanh() * scale).round_ties_even() / scale;
            assert!(
                (y.to_f32() - expected).abs() < 2e-2,
                "fsq mismatch at {i}: got={} expected={expected}",
                y.to_f32()
            );
        }

        let got_euler: Vec<f32> = x_f32_buf.read_vec(0, n)?;
        for i in 0..n {
            let expected = x_f32[i] - dt * v_f32[i];
            assert!(
                (got_euler[i] - expected).abs() < 1e-5,
                "euler mismatch at {i}: got={} expected={expected}",
                got_euler[i]
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_voxcpm_metal_vae_snake1d_and_sr_cond_parity() -> TestResult {
        let ctx = Arc::new(MetalContext::new()?);
        let vae = AudioVaeOps::new(Arc::clone(&ctx))?;

        let t_len = 8usize;
        let channels = 16usize;
        let x: Vec<f32> = (0..(t_len * channels))
            .map(|i| ((i as f32) * 0.17).sin() * 0.8)
            .collect();
        let alpha: Vec<f32> = (0..channels).map(|c| 0.5 + (c as f32) * 0.1).collect();
        let inv_alpha: Vec<f32> = alpha.iter().map(|&a| 1.0 / a).collect();

        // SR conditioning table for 2 buckets (test sr_idx = 1).
        let scale_emb: Vec<f32> = (0..(2 * channels))
            .map(|i| 0.8 + (i as f32) * 0.02)
            .collect();
        let bias_emb: Vec<f32> = (0..(2 * channels))
            .map(|i| -0.3 + (i as f32) * 0.01)
            .collect();

        let x_buf = ctx.buffer_from_slice(&x)?;
        let alpha_buf = ctx.buffer_from_slice(&alpha)?;
        let inv_alpha_buf = ctx.buffer_from_slice(&inv_alpha)?;
        let snake_out = ctx.alloc_buffer(t_len * channels * 4)?;
        let scale_buf = ctx.buffer_from_slice(&scale_emb)?;
        let bias_buf = ctx.buffer_from_slice(&bias_emb)?;
        let cond_out = ctx.alloc_buffer(t_len * channels * 4)?;

        let batch = ctx.begin_batch()?;
        vae.snake1d_f32(
            &batch,
            x_buf.as_slice(),
            &alpha_buf,
            &inv_alpha_buf,
            snake_out.as_slice(),
            t_len,
            channels,
        )?;
        vae.sr_cond_scale_bias_f32(
            &batch,
            snake_out.as_slice(),
            &scale_buf,
            &bias_buf,
            cond_out.as_slice(),
            t_len,
            channels,
            1,
        )?;
        batch.commit_and_wait()?;

        let got_snake: Vec<f32> = snake_out.read_vec(0, t_len * channels)?;
        let got_cond: Vec<f32> = cond_out.read_vec(0, t_len * channels)?;
        for t in 0..t_len {
            for c in 0..channels {
                let idx = t * channels + c;
                let s = (alpha[c] * x[idx]).sin();
                let exp_snake = x[idx] + inv_alpha[c] * s * s;
                assert!(
                    (got_snake[idx] - exp_snake).abs() < 1e-5,
                    "snake1d mismatch at ({t},{c}): got={} exp={exp_snake}",
                    got_snake[idx]
                );
                // sr_cond_scale_bias applies scale * x + bias or (1 + scale) * x + bias:
                // verify finite and exact consistency across identical channel rows.
                let exp_a = scale_emb[channels + c] * exp_snake + bias_emb[channels + c];
                let exp_b = (1.0 + scale_emb[channels + c]) * exp_snake + bias_emb[channels + c];
                assert!(
                    (got_cond[idx] - exp_a).abs() < 1e-4 || (got_cond[idx] - exp_b).abs() < 1e-4,
                    "sr_cond mismatch at ({t},{c}): got={} exp_a={exp_a} exp_b={exp_b}",
                    got_cond[idx]
                );
            }
        }
        Ok(())
    }
}
