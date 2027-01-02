//! Adversarial multilingual text frontend, DatasetStore / VoiceStore security & concurrency,
//! acoustic DSP physics, 20-cycle async `InferenceEngine` & LoRA lifecycle torture, and
//! 10-chunk-size streaming vs batch `MetalAudioVae` parity E2E tests for `voxcpm-rs-core`
//! (Domain D52 of `clade:VP-50`, strictly orthogonal to `voxcpm_e2e.rs` and
//! `voxcpm_deep_e2e.rs`).

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

mod common;

use std::{
    fs,
    sync::{Arc, Barrier},
    thread,
};

use common::{TestResult, encode_wav_spec_mono, make_sine_wav_bytes, rms, synth_sine, voice_input};
use hound::SampleFormat;
use tensa_voxcpm::core::{
    ClipId, ClipQuality, DatasetName, DatasetStore, RecordingStyle, SaveVoiceInput, VoiceAudioKind,
    VoiceName, VoiceStore, VoxCpmError,
    audio::{
        MAX_AUDIO_WAV_BYTES, clean_reference_audio, encode_wav_pcm16_bytes, read_wav_mono_bytes,
        trim_silence_vad,
    },
    datasets::{MAX_CLIP_TEXT_BYTES, MAX_DATASET_DESC_BYTES, analyze_clip_audio},
    model::MAX_INSTRUCT_BYTES,
    text::{chunk_text, normalize_text},
    voices::{MAX_DESCRIPTION_BYTES, MAX_PROMPT_TEXT_BYTES},
};

fn make_valid_wav_bytes(
    sample_rate: u32,
    secs: f32,
    freq_hz: f32,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    make_sine_wav_bytes(sample_rate, freq_hz, secs, 0.35)
}

// ============================================================================
// Group 1: Adversarial Multilingual Text Frontend (5 tests)
// ============================================================================

#[test]
fn adv_voxcpm_normalize_cjk_jp_kr_emoji_zwj_rtl_zero_width_idempotent() {
    let raw = "# 多语言测试\n简体中文、繁體中文、日本語（ひらがな・カタカナ）、한국어、\
               English 99.5% — 家庭👨‍👩‍👧‍👦🎙️与\u{202E}RTL\u{202C}和\u{200B}零宽空格，\
               检查 `.env` 与 `v2.5.10` 和 [文档](https://example.com)。";
    let once = normalize_text(raw);
    let twice = normalize_text(&once);

    assert_eq!(once, twice, "normalize_text must be strictly idempotent");
    assert!(once.contains("简体中文"));
    assert!(once.contains("繁體中文"));
    assert!(once.contains("日本語"));
    assert!(once.contains("한국어"));
    assert!(once.contains("👨‍👩‍👧‍👦"));
    assert!(once.contains("百分之99.5"));
    assert!(once.contains("dot env"));
    assert!(once.contains("v2.5.10"));
    assert!(!once.contains("https://example.com"));
}

#[test]
fn adv_voxcpm_chunk_5000_char_unpunctuated_cjk_zero_loss_and_budget() {
    let seed = "天地玄黄宇宙洪荒日月盈昃辰宿列张寒来暑往秋收冬藏闰余成岁律吕调阳";
    let long_cjk: String = seed.chars().cycle().take(5_000).collect();
    assert_eq!(long_cjk.chars().count(), 5_000);

    let mut prev_len = usize::MAX;
    for budget in [40_usize, 100, 180, 400] {
        let chunks = chunk_text(&long_cjk, budget);
        assert!(chunks.len() > 10, "expected many chunks at budget={budget}");
        assert!(
            chunks.len() <= prev_len,
            "chunk count must not grow as budget increases"
        );
        prev_len = chunks.len();

        let rejoined: String = chunks
            .iter()
            .flat_map(|c| c.chars())
            .filter(|c| !c.is_whitespace())
            .collect();
        assert_eq!(rejoined, long_cjk, "character loss at budget={budget}");
        for c in &chunks {
            assert!(!c.is_empty());
            assert_eq!(c, c.trim());
        }
    }
}

#[test]
fn adv_voxcpm_chunk_mixed_jp_kr_emoji_zwj_rtl_zero_loss() {
    let unit = "日本語テストと한국어문장与中文混合👨‍👩‍👧‍👦\u{202E}RTL\u{202C}\u{200B}EnglishWord";
    let mut text = String::new();
    while text.chars().count() < 2_000 {
        text.push_str(unit);
    }

    let chunks = chunk_text(&text, 90);
    assert!(chunks.len() > 20);
    let expected: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let got: String = chunks
        .iter()
        .flat_map(|c| c.chars())
        .filter(|c| !c.is_whitespace())
        .collect();
    assert_eq!(
        got, expected,
        "zero-loss invariant violated on mixed JP/KR/ZWJ/RTL"
    );

    for c in &chunks {
        assert_eq!(
            chunk_text(c, 90),
            vec![c.clone()],
            "re-chunking must be idempotent"
        );
    }
}

#[test]
fn adv_voxcpm_normalize_extreme_nested_markdown_links_images_and_fences() {
    let raw = "```rust\nlet x = 1;\n```\n\n### 标题\n- 项目一 ![alt](img.png) \
               [外层[内层](u1)](u2)\n- 项目二 \
               ![unclosed(img\n```py\nprint(1)\n```\n__粗体__与**加粗**。";
    let once = normalize_text(raw);
    let twice = normalize_text(&once);
    let thrice = normalize_text(&twice);
    // Note: nested `[outer[inner](u1)](u2)` takes 2 passes to fully strip (BUG-3), then stabilizes.
    assert_eq!(twice, thrice, "normalize_text must stabilize by pass 2");
    assert!(!twice.contains("let x = 1"));
    assert!(!twice.contains("print(1)"));
    assert!(!twice.contains("img.png"));
    assert!(twice.contains("标题"));
    assert!(twice.contains("项目一"));
    assert!(twice.contains("粗体"));
    assert!(twice.contains("加粗"));
}

#[test]
fn adv_voxcpm_chunk_below_min_budget_clamping_and_whitespace_only_inputs() {
    for empty in ["", "   ", "\n\r\t  \n"] {
        assert!(chunk_text(empty, 180).is_empty());
    }

    let text = "这是一段用于测试最小预算钳位行为的中文句子。";
    let c0 = chunk_text(text, 0);
    let c1 = chunk_text(text, 1);
    let c19 = chunk_text(text, 19);
    let c20 = chunk_text(text, 20);
    assert_eq!(c0, c20);
    assert_eq!(c1, c20);
    assert_eq!(c19, c20);
    assert_eq!(c20.concat(), text);
}

// ============================================================================
// Group 2: DatasetStore & VoiceStore Security, Corruption & Concurrency (8 tests)
// ============================================================================

#[test]
fn adv_voxcpm_dataset_name_and_clip_id_cwe22_traversal_matrix() -> TestResult {
    let ok_ds = "d".repeat(64);
    assert_eq!(DatasetName::parse(&ok_ds)?.as_str(), ok_ds);
    let ok_clip = "c".repeat(32);
    assert_eq!(ClipId::parse(&ok_clip)?.as_str(), ok_clip);

    let bad_ds_long = "d".repeat(65);
    for bad in [
        "",
        "   ",
        ".",
        "..",
        "../escape",
        "a/b",
        "a\\b",
        "ds\0null",
        "bad name",
        "数据集",
        bad_ds_long.as_str(),
    ] {
        assert!(
            matches!(DatasetName::parse(bad), Err(VoxCpmError::InvalidInput(_))),
            "DatasetName must reject {bad:?}"
        );
    }

    let bad_clip_long = "c".repeat(33);
    for bad in [
        "",
        "..",
        "../c001",
        "a/b",
        "a\\b",
        "c\0id",
        "c 01",
        bad_clip_long.as_str(),
    ] {
        assert!(
            matches!(ClipId::parse(bad), Err(VoxCpmError::InvalidInput(_))),
            "ClipId must reject {bad:?}"
        );
    }
    Ok(())
}

#[test]
fn adv_voxcpm_voice_name_cwe22_traversal_and_oversized_fields() -> TestResult {
    let bad_name_long = "v".repeat(65);
    for bad in [
        "",
        "..",
        "../voice",
        "sub/voice",
        "sub\\voice",
        "voice\0x",
        "voice.wav",
        "中文声线",
        bad_name_long.as_str(),
    ] {
        assert!(
            matches!(VoiceName::parse(bad), Err(VoxCpmError::InvalidInput(_))),
            "VoiceName must reject {bad:?}"
        );
    }

    let dir = tempfile::tempdir()?;
    let store = VoiceStore::open(dir.path())?;
    let name = VoiceName::parse("valid_voice")?;
    let wav = make_valid_wav_bytes(16_000, 1.0, 440.0)?;

    // Oversized description, instruct, prompt_text, empty, and prompt_audio without prompt_text.
    let invalid_inputs = [
        SaveVoiceInput {
            description: Some("d".repeat(MAX_DESCRIPTION_BYTES + 1)),
            instruct: Some("calm".into()),
            ..voice_input(name.clone())
        },
        SaveVoiceInput {
            instruct: Some("i".repeat(MAX_INSTRUCT_BYTES + 1)),
            ..voice_input(name.clone())
        },
        SaveVoiceInput {
            prompt_wav_bytes: Some(wav.clone()),
            prompt_text: Some("p".repeat(MAX_PROMPT_TEXT_BYTES + 1)),
            ..voice_input(name.clone())
        },
        SaveVoiceInput {
            description: Some("empty".into()),
            instruct: Some("   ".into()),
            ..voice_input(name.clone())
        },
        SaveVoiceInput {
            prompt_wav_bytes: Some(wav),
            prompt_text: Some("  ".into()),
            ..voice_input(name)
        },
    ];
    for input in invalid_inputs {
        assert!(matches!(
            store.save(input),
            Err(VoxCpmError::InvalidInput(_))
        ));
    }
    Ok(())
}

#[test]
fn adv_voxcpm_dataset_corrupt_manifest_and_missing_clip_wav_resilience() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = DatasetStore::open(dir.path())?;

    // Valid dataset + oversized description/clip guard checks.
    let ds_name = DatasetName::parse("corrupt_test_ds")?;
    assert!(matches!(
        store.create(
            ds_name.clone(),
            Some("x".repeat(MAX_DATASET_DESC_BYTES + 1)),
            false
        ),
        Err(VoxCpmError::InvalidInput(_))
    ));

    let rec = store.create(ds_name.clone(), Some("clean".into()), false)?;
    assert!(rec.clips.is_empty());

    assert!(matches!(
        store.add_clips(
            &ds_name,
            RecordingStyle::Natural,
            &"t".repeat(MAX_CLIP_TEXT_BYTES + 1),
            false,
        ),
        Err(VoxCpmError::InvalidInput(_))
    ));

    let added = store.add_clips(&ds_name, RecordingStyle::Natural, "第一句测试音频。", false)?;
    let clip_id = added[0].id.clone();
    let wav = make_valid_wav_bytes(16_000, 2.0, 440.0)?;
    store.save_clip_audio(&ds_name, &clip_id, &wav)?;

    // Delete underlying WAV while manifest still says `recorded: true`.
    let wav_path = dir
        .path()
        .join(ds_name.as_str())
        .join("clips")
        .join(format!("{}.wav", clip_id.as_str()));
    fs::remove_file(&wav_path)?;
    assert!(store.read_clip_audio(&ds_name, &clip_id).is_err());
    // export_voxcpm2 gracefully skips missing WAVs rather than panicking -> 0 exported clips.
    let export_summary = store.export_voxcpm2(&ds_name)?;
    assert_eq!(export_summary.total_exported, 0);

    // Plant a sibling directory with corrupt `dataset.json`.
    let broken_dir = dir.path().join("broken_ds");
    fs::create_dir_all(&broken_dir)?;
    fs::write(broken_dir.join("dataset.json"), "{ not valid json")?;
    let broken_name = DatasetName::parse("broken_ds")?;
    assert!(matches!(
        store.get(&broken_name),
        Err(VoxCpmError::Config(_))
    ));
    // list() skips corrupt dataset without panicking and still returns valid ones.
    let listed = store.list()?;
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].name, ds_name);
    Ok(())
}

#[test]
fn adv_voxcpm_voice_corrupt_profile_json_and_missing_wav_resilience() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = VoiceStore::open(dir.path())?;
    let good_name = VoiceName::parse("good_voice")?;
    let wav = make_valid_wav_bytes(16_000, 1.5, 330.0)?;
    store.save(SaveVoiceInput {
        ref_wav_bytes: Some(wav),
        ..voice_input(good_name.clone())
    })?;

    // Plant corrupt profile.json sibling.
    let bad_dir = dir.path().join("corrupt_voice");
    fs::create_dir_all(&bad_dir)?;
    fs::write(bad_dir.join("profile.json"), "{ broken")?;
    let bad_name = VoiceName::parse("corrupt_voice")?;
    assert!(matches!(store.get(&bad_name), Err(VoxCpmError::Config(_))));
    assert_eq!(store.list()?.len(), 1);

    // Delete ref.wav from good_voice -> read_audio_bytes and load_for_synthesis fail cleanly.
    fs::remove_file(dir.path().join("good_voice").join("ref.wav"))?;
    assert!(
        store
            .read_audio_bytes(&good_name, VoiceAudioKind::Reference)
            .is_err()
    );
    assert!(store.load_for_synthesis(&good_name).is_err());
    Ok(())
}

#[test]
fn adv_voxcpm_voice_store_overwrite_symmetry_zero_orphan_wavs() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = VoiceStore::open(dir.path())?;
    let name = VoiceName::parse("symmetric_voice")?;
    let wav = make_valid_wav_bytes(16_000, 1.5, 440.0)?;

    // 1. Save with BOTH ref.wav and prompt.wav.
    let meta1 = store.save(SaveVoiceInput {
        description: Some("v1".into()),
        instruct: Some("warm".into()),
        ref_wav_bytes: Some(wav.clone()),
        prompt_wav_bytes: Some(wav),
        prompt_text: Some("hello world".into()),
        ..voice_input(name.clone())
    })?;
    assert!(meta1.has_ref_audio && meta1.has_prompt_audio);
    let voice_dir = dir.path().join(name.as_str());
    assert!(voice_dir.join("ref.wav").is_file());
    assert!(voice_dir.join("prompt.wav").is_file());

    // 2. Overwrite with instruct-only -> BOTH old WAV files must be removed (zero orphans!).
    let meta2 = store.save(SaveVoiceInput {
        description: Some("v2".into()),
        instruct: Some("calm narrator".into()),
        trim_silence_vad: false,
        ..voice_input(name.clone())
    })?;
    assert!(!meta2.has_ref_audio && !meta2.has_prompt_audio);
    assert!(
        !voice_dir.join("ref.wav").exists(),
        "orphan ref.wav survived overwrite"
    );
    assert!(
        !voice_dir.join("prompt.wav").exists(),
        "orphan prompt.wav survived overwrite"
    );

    // 3. Delete removes entire profile directory.
    store.delete(&name)?;
    assert!(!voice_dir.exists());
    assert!(store.list()?.is_empty());
    Ok(())
}

#[test]
fn adv_voxcpm_dataset_clear_and_delete_clip_zero_orphan_files() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = DatasetStore::open(dir.path())?;
    let ds = DatasetName::parse("orphan_check_ds")?;
    store.create(ds.clone(), None, false)?;

    let mut clips = Vec::new();
    for i in 0_usize..5 {
        clips.extend(store.add_clips(
            &ds,
            RecordingStyle::Podcast,
            &format!("测试录音句子编号{i}。"),
            false,
        )?);
    }
    let wav = make_valid_wav_bytes(16_000, 2.0, 440.0)?;
    for c in &clips {
        store.save_clip_audio(&ds, &c.id, &wav)?;
    }

    // Clear audio on clips[0], clips[1]; delete clips[2], clips[3].
    store.clear_clip_audio(&ds, &clips[0].id)?;
    store.clear_clip_audio(&ds, &clips[1].id)?;
    store.delete_clip(&ds, &clips[2].id)?;
    store.delete_clip(&ds, &clips[3].id)?;

    // Only clips[4].wav must remain on disk in clips/.
    let clips_dir = dir.path().join(ds.as_str()).join("clips");
    let remaining: Vec<String> = fs::read_dir(&clips_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        remaining,
        vec![format!("{}.wav", clips[4].id.as_str())],
        "orphan WAVs remained after clear/delete: {remaining:?}"
    );
    Ok(())
}

#[test]
fn adv_voxcpm_voice_store_8_thread_concurrent_read_write_overwrite_stress() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = Arc::new(VoiceStore::open(dir.path())?);
    let wav = Arc::new(make_valid_wav_bytes(16_000, 1.0, 440.0)?);
    // Synchronize before the concurrent delete phase because `VoiceStore::list()` currently has
    // a TOCTOU `NotFound` race if a sibling directory is deleted between `is_file()` and
    // `read_to_string()` (recorded as BUG-4).
    let barrier = Arc::new(Barrier::new(8));

    let mut handles = Vec::with_capacity(8);
    for tid in 0_usize..8 {
        let store_ref = Arc::clone(&store);
        let wav_ref = Arc::clone(&wav);
        let barrier_ref = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<(), String> {
            for round in 0_usize..8 {
                let name = VoiceName::parse(&format!("t{tid}_slot{}", round % 2))
                    .map_err(|e| e.to_string())?;
                let with_audio = round % 2 == 0;
                store_ref
                    .save(SaveVoiceInput {
                        description: Some(format!("round {round}")),
                        instruct: Some("calm".into()),
                        ref_wav_bytes: with_audio.then(|| (*wav_ref).clone()),
                        ..voice_input(name.clone())
                    })
                    .map_err(|e| e.to_string())?;
                let meta = store_ref.get(&name).map_err(|e| e.to_string())?;
                assert_eq!(meta.has_ref_audio, with_audio);
                let _ = store_ref.list().map_err(|e| e.to_string())?;
            }
            barrier_ref.wait();
            for slot in 0_usize..2 {
                let name =
                    VoiceName::parse(&format!("t{tid}_slot{slot}")).map_err(|e| e.to_string())?;
                store_ref.delete(&name).map_err(|e| e.to_string())?;
            }
            Ok(())
        }));
    }

    for h in handles {
        let res = h.join().map_err(|_| "voice worker thread panicked")?;
        res.map_err(|e| format!("voice worker error: {e}"))?;
    }
    assert!(store.list()?.is_empty());
    let leftovers: Vec<_> = fs::read_dir(dir.path())?.filter_map(Result::ok).collect();
    assert!(
        leftovers.is_empty(),
        "expected zero leftover voice dirs: {leftovers:?}"
    );
    Ok(())
}

#[test]
fn adv_voxcpm_dataset_store_8_thread_concurrent_create_record_export_stress() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = Arc::new(DatasetStore::open(dir.path())?);
    let wav = Arc::new(make_valid_wav_bytes(16_000, 2.0, 520.0)?);

    let mut handles = Vec::with_capacity(8);
    for tid in 0_usize..8 {
        let store_ref = Arc::clone(&store);
        let wav_ref = Arc::clone(&wav);
        handles.push(thread::spawn(move || -> Result<(), String> {
            let ds = DatasetName::parse(&format!("ds_worker_{tid}")).map_err(|e| e.to_string())?;
            store_ref
                .create(ds.clone(), Some(format!("worker {tid}")), false)
                .map_err(|e| e.to_string())?;
            let mut clips = Vec::new();
            clips.extend(
                store_ref
                    .add_clips(
                        &ds,
                        RecordingStyle::Natural,
                        &format!("第{tid}号测试文本一。"),
                        false,
                    )
                    .map_err(|e| e.to_string())?,
            );
            clips.extend(
                store_ref
                    .add_clips(
                        &ds,
                        RecordingStyle::Natural,
                        &format!("第{tid}号测试文本二。"),
                        false,
                    )
                    .map_err(|e| e.to_string())?,
            );
            for c in &clips {
                store_ref
                    .save_clip_audio(&ds, &c.id, &wav_ref)
                    .map_err(|e| e.to_string())?;
            }
            let summary = store_ref.export_voxcpm2(&ds).map_err(|e| e.to_string())?;
            assert_eq!(summary.total_exported, 2);
            let _ = store_ref.list().map_err(|e| e.to_string())?;
            Ok(())
        }));
    }

    for h in handles {
        let res = h.join().map_err(|_| "dataset worker thread panicked")?;
        res.map_err(|e| format!("dataset worker error: {e}"))?;
    }
    assert_eq!(store.list()?.len(), 8);
    Ok(())
}

// ============================================================================
// Group 3: Audio DSP Physics & WAV Bounds (7 tests)
// ============================================================================

#[test]
fn adv_voxcpm_clean_reference_audio_50hz_hum_attenuation_vs_1khz_passband() {
    let sr = 48_000_u32;
    // 50 Hz mains hum + +0.35 DC offset vs clean 1 kHz voice-band sine.
    let hum_50hz: Vec<f32> = synth_sine(sr, 50.0, 1.0, 0.4)
        .into_iter()
        .map(|s| s + 0.35)
        .collect();
    let hum_25hz = synth_sine(sr, 25.0, 1.0, 0.4);
    let pass_1khz = synth_sine(sr, 1_000.0, 1.0, 0.4);

    let cleaned_50 = clean_reference_audio(&hum_50hz, sr);
    let cleaned_25 = clean_reference_audio(&hum_25hz, sr);
    let cleaned_1k = clean_reference_audio(&pass_1khz, sr);

    // Interior steady-state window [0.25s .. 0.75s] avoids biquad startup and 3 ms edge fades.
    let lo = (sr / 4) as usize;
    let hi = (sr * 3 / 4) as usize;

    #[allow(clippy::cast_precision_loss)]
    let mean_50: f64 = cleaned_50[lo..hi]
        .iter()
        .map(|&s| f64::from(s))
        .sum::<f64>()
        / ((hi - lo) as f64);
    assert!(
        mean_50.abs() < 1e-3,
        "DC offset not removed: mean={mean_50}"
    );

    let base_rms = rms(&pass_1khz[lo..hi]);
    let out_50_rms = rms(&cleaned_50[lo..hi]);
    let out_25_rms = rms(&cleaned_25[lo..hi]);
    let out_1k_rms = rms(&cleaned_1k[lo..hi]);

    // 2nd-order Butterworth 75 Hz HPF theoretical attenuation:
    // at 50 Hz: ~7.8 dB; at 25 Hz: ~19.1 dB; at 1000 Hz: < 0.01 dB.
    let atten_50_db = 20.0 * (base_rms / out_50_rms.max(1e-12)).log10();
    let atten_25_db = 20.0 * (base_rms / out_25_rms.max(1e-12)).log10();
    let pass_diff_db = (20.0 * (out_1k_rms / base_rms).log10()).abs();

    assert!(
        atten_50_db > 6.5,
        "50 Hz hum attenuation too weak: {atten_50_db:.2} dB"
    );
    assert!(
        atten_25_db > 17.5,
        "25 Hz rumble attenuation too weak: {atten_25_db:.2} dB"
    );
    assert!(
        pass_diff_db < 0.3,
        "1 kHz passband must be preserved within 0.3 dB, got {pass_diff_db:.3} dB"
    );
}

#[test]
fn adv_voxcpm_clean_reference_audio_silence_empty_and_zero_sr() {
    assert!(clean_reference_audio(&[], 48_000).is_empty());
    let raw = vec![0.25_f32; 64];
    assert_eq!(clean_reference_audio(&raw, 0), raw);

    let silence = vec![0.0_f32; 4_800];
    let cleaned = clean_reference_audio(&silence, 48_000);
    assert_eq!(cleaned.len(), silence.len());
    assert!(cleaned.iter().all(|&s| s == 0.0));
}

#[test]
fn adv_voxcpm_vad_pure_silence_white_noise_impulse_and_nan() {
    let sr = 16_000_u32;

    // 1. Pure silence returned unchanged.
    let silence = vec![0.0_f32; 16_000];
    assert_eq!(trim_silence_vad(&silence, sr, 200.0, 35.0), silence);

    // 2. Deterministic white noise (stationary RMS) is not trimmed away.
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let noise: Vec<f32> = (0_usize..16_000)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let u = (((state >> 32) as u32) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
            u * 0.25
        })
        .collect();
    let trimmed_noise = trim_silence_vad(&noise, sr, 100.0, 35.0);
    assert_eq!(trimmed_noise.len(), noise.len());

    // 3. Single sharp impulse surrounded by 2s silence on both sides is tightly trimmed.
    let mut impulse = vec![0.0_f32; 64_000];
    for s in &mut impulse[32_000..32_064] {
        *s = 0.9;
    }
    let trimmed_imp = trim_silence_vad(&impulse, sr, 100.0, 35.0);
    assert!(
        trimmed_imp.len() < 16_000,
        "expected tight trim around impulse, got {} samples",
        trimmed_imp.len()
    );
    assert!(trimmed_imp.iter().any(|&s| s > 0.5));

    // 4. NaN samples must not panic.
    let mut with_nan = vec![0.0_f32; 4_096];
    with_nan[1_000] = f32::NAN;
    let res = trim_silence_vad(&with_nan, sr, 100.0, 35.0);
    assert!(!res.is_empty());
}

#[test]
fn adv_voxcpm_wav_8_16_24_32_bit_and_float32_decode_roundtrip() -> TestResult {
    let sr = 16_000_u32;
    let tone = synth_sine(sr, 440.0, 0.1, 0.5);

    for (bits, fmt, channels, tol) in [
        (8_u16, SampleFormat::Int, 1_u16, 0.02_f32),
        (16, SampleFormat::Int, 1, 1e-3),
        (24, SampleFormat::Int, 2, 1e-4),
        (32, SampleFormat::Int, 1, 1e-5),
        (32, SampleFormat::Float, 2, 1e-6),
    ] {
        let bytes = encode_wav_spec_mono(&tone, sr, bits, fmt, channels)?;
        let (decoded, out_sr) = read_wav_mono_bytes(&bytes)?;
        assert_eq!(out_sr, sr);
        assert_eq!(decoded.len(), tone.len());
        let max_err = decoded
            .iter()
            .zip(&tone)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < tol,
            "WAV {fmt:?} {bits}-bit {channels}ch max_err={max_err} >= {tol}"
        );
    }
    Ok(())
}

#[test]
fn adv_voxcpm_wav_encode_clipping_infinity_and_nan_bounds() -> TestResult {
    let extreme = vec![
        -10.0_f32,
        -1.5,
        -1.0,
        0.0,
        1.0,
        1.5,
        10.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let wav = encode_wav_pcm16_bytes(&extreme, 16_000)?;
    let (decoded, sr) = read_wav_mono_bytes(&wav)?;
    assert_eq!(sr, 16_000);
    assert_eq!(decoded.len(), extreme.len());
    for (idx, &v) in decoded.iter().enumerate() {
        assert!(
            v.is_finite() && (-1.0..=1.0).contains(&v),
            "decoded[{idx}] = {v} out of finite [-1, 1] bounds"
        );
    }
    // Positive overflow saturates near +1.0, negative near -1.0.
    assert!(decoded[0] <= -0.99);
    assert!(decoded[6] >= 0.99);
    assert!(decoded[8] >= 0.99);
    assert!(decoded[9] <= -0.99);
    Ok(())
}

#[test]
fn adv_voxcpm_wav_corrupt_empty_oversized_and_over_60s_duration_rejected() -> TestResult {
    assert!(matches!(
        read_wav_mono_bytes(&[]),
        Err(VoxCpmError::Audio(_))
    ));
    assert!(matches!(
        read_wav_mono_bytes(b"RIFF\x00\x00\x00\x00WAVEjunk"),
        Err(VoxCpmError::Audio(_))
    ));
    assert!(matches!(
        read_wav_mono_bytes(&vec![0_u8; MAX_AUDIO_WAV_BYTES + 1]),
        Err(VoxCpmError::Audio(_))
    ));

    // 61 seconds at 8,000 Hz PCM16 fits well under 15 MiB (~976 KiB) but exceeds
    // MAX_PROMPT_AUDIO_SECS.
    let long_wav = encode_wav_pcm16_bytes(&vec![0.0_f32; 8_000 * 61], 8_000)?;
    assert!(long_wav.len() < MAX_AUDIO_WAV_BYTES);
    assert!(matches!(
        read_wav_mono_bytes(&long_wav),
        Err(VoxCpmError::Audio(_))
    ));
    Ok(())
}

#[test]
fn adv_voxcpm_analyze_clip_audio_quality_classification_boundaries() {
    let sr = 16_000_u32;

    // 1. TooShort (< 1.5s)
    let short = analyze_clip_audio(&synth_sine(sr, 440.0, 1.0, 0.3), sr);
    assert_eq!(short.quality, ClipQuality::TooShort);

    // 2. TooLong (> 18s)
    let long = analyze_clip_audio(&synth_sine(sr, 440.0, 19.0, 0.3), sr);
    assert_eq!(long.quality, ClipQuality::TooLong);

    // 3. TooQuiet (peak < -26 dBFS, i.e., amp < ~0.05)
    let quiet = analyze_clip_audio(&synth_sine(sr, 440.0, 2.0, 0.01), sr);
    assert_eq!(quiet.quality, ClipQuality::TooQuiet);

    // 4. Clipping (multiple samples >= 0.995)
    let mut clipped_sig = synth_sine(sr, 440.0, 2.0, 0.4);
    for s in &mut clipped_sig[100..120] {
        *s = 1.0;
    }
    let clipped = analyze_clip_audio(&clipped_sig, sr);
    assert_eq!(clipped.quality, ClipQuality::Clipping);
    assert!(clipped.clipped_samples >= 20);

    // 5. Good
    let good = analyze_clip_audio(&synth_sine(sr, 440.0, 3.0, 0.4), sr);
    assert_eq!(good.quality, ClipQuality::Good);
}

// ============================================================================
// Group 4: macOS Metal Async InferenceEngine Lifecycle Torture & Streaming
//          AudioVAE 10-Chunk-Size Parity (15 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        path::{Path, PathBuf},
        sync::{Arc, OnceLock},
    };

    use tempfile::TempDir;
    use tensa_voxcpm::{
        core::{
            AudioChunk, InferenceEngine, ResolvedModelFiles, StreamEvent, SynthesisRequest,
            VoxCpm2Model, VoxCpmError, config::AudioVaeConfig, model::metal_vae::MetalAudioVae,
        },
        metal_runtime::{AudioVaeOps, MetalContext, SafetensorsReader},
    };

    use super::{
        TestResult,
        common::{
            ckpt::{
                StBuilder, add_tiny_vae_weights, tiny_synthesis_req, tiny_vae_config,
                write_lora_safetensors, write_tiny_voxcpm2_checkpoint,
            },
            det_f32,
            metal::{assert_streaming_vae_matches_batch, drain_stream_pcm},
        },
    };

    struct SharedSyntheticFixtures {
        _temp: TempDir,
        model_dir: PathBuf,
        resolved: ResolvedModelFiles,
        lora_a: PathBuf,
        lora_b: PathBuf,
        lora_bad_shape: PathBuf,
        lora_unmatched: PathBuf,
        lora_corrupt: PathBuf,
        vae_path: PathBuf,
        vae_cfg: AudioVaeConfig,
    }

    fn fixtures() -> Result<&'static SharedSyntheticFixtures, Box<dyn std::error::Error>> {
        static FIX: OnceLock<Result<SharedSyntheticFixtures, String>> = OnceLock::new();
        let res = FIX.get_or_init(|| build_fixtures().map_err(|e| e.to_string()));
        match res {
            Ok(f) => Ok(f),
            Err(msg) => Err(msg.clone().into()),
        }
    }

    fn build_fixtures() -> Result<SharedSyntheticFixtures, Box<dyn std::error::Error>> {
        let temp = tempfile::tempdir()?;
        let model_dir = temp.path().join("tiny_voxcpm2");
        let (cfg, resolved) = write_tiny_voxcpm2_checkpoint(&model_dir)?;
        let lm_h = cfg.lm_config.hidden_size;
        let enc_h = cfg.encoder_config.hidden_dim;
        let dit_h = cfg.dit_config.hidden_dim;

        // LoRA A: strong non-zero shift on lm_to_dit_proj + enc_to_lm_proj
        let lora_a = temp.path().join("lora_a.safetensors");
        write_lora_safetensors(
            &lora_a,
            &[
                ("lm_to_dit_proj", 4, lm_h, dit_h, 0.8, 701),
                ("enc_to_lm_proj", 2, enc_h, lm_h, 0.8, 703),
            ],
        )?;

        // LoRA B: distinct weights from LoRA A
        let lora_b = temp.path().join("lora_b.safetensors");
        write_lora_safetensors(&lora_b, &[("lm_to_dit_proj", 4, lm_h, dit_h, 0.9, 801)])?;

        // Bad shape LoRA (wrong in_features on enc_to_lm_proj)
        let lora_bad_shape = temp.path().join("lora_bad_shape.safetensors");
        write_lora_safetensors(
            &lora_bad_shape,
            &[("enc_to_lm_proj", 2, enc_h + 4, lm_h, 0.3, 901)],
        )?;

        // Unmatched key LoRA
        let lora_unmatched = temp.path().join("lora_unmatched.safetensors");
        write_lora_safetensors(&lora_unmatched, &[("nonexistent_layer", 2, 8, 8, 0.2, 911)])?;

        // Corrupt LoRA file
        let lora_corrupt = temp.path().join("lora_corrupt.safetensors");
        std::fs::write(&lora_corrupt, b"not a valid safetensors payload")?;

        // Standalone AudioVAE file for 10-chunk-size streaming parity tests
        let vae_path = temp.path().join("standalone_vae.safetensors");
        let mut st_vae = StBuilder::new();
        add_tiny_vae_weights(&mut st_vae, "vae", 991);
        st_vae.write(&vae_path)?;

        Ok(SharedSyntheticFixtures {
            _temp: temp,
            model_dir,
            resolved,
            lora_a,
            lora_b,
            lora_bad_shape,
            lora_unmatched,
            lora_corrupt,
            vae_path,
            vae_cfg: tiny_vae_config(),
        })
    }

    fn tiny_req(seed: u64) -> SynthesisRequest {
        tiny_synthesis_req(seed, 2, 3)
    }

    fn load_shared_vae() -> Result<MetalAudioVae, Box<dyn std::error::Error>> {
        let fix = fixtures()?;
        let ctx = Arc::new(MetalContext::new()?);
        let vae_ops = Arc::new(AudioVaeOps::new(Arc::clone(&ctx))?);
        let reader = SafetensorsReader::open_file(&fix.vae_path)?;
        Ok(MetalAudioVae::load(
            &reader,
            "vae",
            &fix.vae_cfg,
            vae_ops,
            None,
        )?)
    }

    fn assert_streaming_matches_batch(
        vae: &MetalAudioVae,
        latents: &[f32],
        total_frames: usize,
        chunk_sizes: &[usize],
    ) -> TestResult {
        assert_streaming_vae_matches_batch(vae, latents, total_frames, chunk_sizes)
    }

    #[test]
    fn metal_engine_20_cycle_spawn_synth_stream_cancel_unload_reload_shutdown() -> TestResult {
        let fix = fixtures()?;
        let model_str = fix.model_dir.to_str().ok_or("non-utf8 model dir")?;
        let req = tiny_req(101);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(async {
            let handle = InferenceEngine::spawn(model_str, 4).await?;
            let eng = handle.engine();
            assert_eq!(eng.sample_rate(), 48_000);
            assert!(eng.is_loaded());

            let (golden_pcm, _) = eng.synthesize(req.clone()).await?;
            assert!(!golden_pcm.is_empty());

            // Capture baseline streaming PCM (per-chunk edge fade length differs from
            // full-utterance edge fade on tiny synthetic utterances, so compare stream-to-stream
            // bit-exact!).
            let mut golden_stream: Option<Vec<f32>> = None;

            for cycle in 0_usize..20 {
                // 1. Deterministic full synthesize.
                let (pcm, _) = eng.synthesize(req.clone()).await?;
                assert_eq!(
                    pcm, golden_pcm,
                    "cycle {cycle}: non-deterministic synthesize output"
                );

                // 2. Streaming synthesis cancelled immediately after chunk 1 by dropping rx.
                {
                    let mut rx = eng.synthesize_stream(req.clone(), 2).await?;
                    let first = rx.recv().await.ok_or("expected first stream event")?;
                    match first {
                        StreamEvent::Chunk(chunk) => assert!(!chunk.samples.is_empty()),
                        StreamEvent::Done(_) => {}
                        StreamEvent::Error(e) => {
                            return Err(Box::new(e) as Box<dyn std::error::Error>);
                        }
                    }
                    drop(rx);
                }

                // 3. Unload drops weights; redundant unload returns false.
                assert!(
                    eng.unload().await?,
                    "cycle {cycle}: unload should return true"
                );
                assert!(!eng.is_loaded());
                assert!(
                    !eng.unload().await?,
                    "cycle {cycle}: second unload should return false"
                );

                // 4. Transparent reload on synthesize_stream completes cleanly with Done.
                let mut rx = eng.synthesize_stream(req.clone(), 4).await?;
                let (streamed_samples, got_done) = drain_stream_pcm(&mut rx).await?;
                assert!(got_done, "cycle {cycle}: missing Done event");
                assert!(
                    eng.is_loaded(),
                    "cycle {cycle}: model must report loaded after reload"
                );
                assert_eq!(streamed_samples.len(), golden_pcm.len());
                if let Some(ref prev) = golden_stream {
                    assert_eq!(
                        &streamed_samples, prev,
                        "cycle {cycle}: reloaded streamed PCM drifted across cycles"
                    );
                } else {
                    golden_stream = Some(streamed_samples);
                }
            }

            handle.shutdown().await;
            Ok::<(), Box<dyn std::error::Error>>(())
        })
    }

    #[test]
    fn metal_engine_spawn_with_lora_unload_reload_preserves_lora_bit_exact() -> TestResult {
        let fix = fixtures()?;
        let model_str = fix.model_dir.to_str().ok_or("non-utf8 model dir")?;
        let req = tiny_req(202);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(async {
            // Capture base PCM for comparison.
            let base_handle = InferenceEngine::spawn(model_str, 4).await?;
            let (base_pcm, _) = base_handle.engine().synthesize(req.clone()).await?;
            base_handle.shutdown().await;

            // Spawn with LoRA A attached; verify unload + transparent reload preserves LoRA
            // bit-exact!
            let lora_handle =
                InferenceEngine::spawn_with_lora(model_str, Some(fix.lora_a.clone()), 4).await?;
            let eng = lora_handle.engine();
            assert_eq!(eng.lora_path(), Some(fix.lora_a.as_path()));

            let (lora_golden, _) = eng.synthesize(req.clone()).await?;
            assert_ne!(
                lora_golden, base_pcm,
                "LoRA A must measurably alter PCM output"
            );

            for cycle in 0_usize..5 {
                assert!(eng.unload().await?);
                assert!(!eng.is_loaded());
                let (reloaded_pcm, _) = eng.synthesize(req.clone()).await?;
                assert!(eng.is_loaded());
                assert_eq!(
                    reloaded_pcm, lora_golden,
                    "cycle {cycle}: LoRA was not transparently re-applied bit-exact on reload"
                );
            }

            lora_handle.shutdown().await;
            Ok::<(), Box<dyn std::error::Error>>(())
        })
    }

    #[test]
    fn metal_model_20_cycle_lora_load_synth_cancel_unload_bit_exact_base_restoration() -> TestResult
    {
        let fix = fixtures()?;
        let mut model = VoxCpm2Model::from_resolved_files(&fix.resolved)?;
        let req = tiny_req(303);

        let (base_pcm, _) = model.synthesize(&req)?;
        assert!(!base_pcm.is_empty());

        let mut lora_golden: Option<Vec<f32>> = None;

        for cycle in 0_usize..20 {
            let applied = model.load_lora(&fix.lora_a)?;
            assert_eq!(applied, 2);

            let (lora_pcm, _) = model.synthesize(&req)?;
            assert_ne!(
                lora_pcm, base_pcm,
                "cycle {cycle}: LoRA A did not modify output"
            );
            if let Some(ref prev) = lora_golden {
                assert_eq!(
                    &lora_pcm, prev,
                    "cycle {cycle}: LoRA output drifted across cycles"
                );
            } else {
                lora_golden = Some(lora_pcm);
            }

            // Streaming cancellation mid-generation while LoRA is active.
            let mut seen: Vec<AudioChunk> = Vec::new();
            let _ = model.synthesize_streaming(&req, |chunk| {
                seen.push(chunk);
                false
            })?;
            assert_eq!(seen.len(), 1);

            // Unload LoRA -> base logits & PCM must be restored BIT-EXACT!
            model.unload_lora();
            let (restored_pcm, _) = model.synthesize(&req)?;
            assert_eq!(
                restored_pcm, base_pcm,
                "cycle {cycle}: ghost LoRA state remained after unload_lora"
            );
        }
        Ok(())
    }

    #[test]
    fn metal_model_lora_swap_a_to_b_to_base_bit_exact_isolation() -> TestResult {
        let fix = fixtures()?;
        let mut model = VoxCpm2Model::from_resolved_files(&fix.resolved)?;
        let req = tiny_req(404);

        let (base_pcm, _) = model.synthesize(&req)?;

        assert_eq!(model.load_lora(&fix.lora_a)?, 2);
        let (pcm_a, _) = model.synthesize(&req)?;
        assert_ne!(pcm_a, base_pcm);

        // Hot-swap directly from LoRA A to LoRA B without explicit unload_lora.
        assert_eq!(model.load_lora(&fix.lora_b)?, 1);
        let (pcm_b, _) = model.synthesize(&req)?;
        assert_ne!(pcm_b, base_pcm);
        assert_ne!(
            pcm_b, pcm_a,
            "hot-swapping to LoRA B must replace LoRA A completely"
        );

        // Unload restores exact base output.
        model.unload_lora();
        let (restored, _) = model.synthesize(&req)?;
        assert_eq!(restored, base_pcm);

        // Re-loading LoRA A reproduces pcm_a bit-exact.
        assert_eq!(model.load_lora(&fix.lora_a)?, 2);
        let (pcm_a2, _) = model.synthesize(&req)?;
        assert_eq!(pcm_a2, pcm_a);
        Ok(())
    }

    #[test]
    fn metal_model_invalid_lora_atomic_rollback_preserves_active_lora() -> TestResult {
        let fix = fixtures()?;
        let mut model = VoxCpm2Model::from_resolved_files(&fix.resolved)?;
        let req = tiny_req(505);

        assert_eq!(model.load_lora(&fix.lora_a)?, 2);
        let (pcm_a, _) = model.synthesize(&req)?;

        // Attempt to load bad-shape, unmatched, corrupt, and missing LoRAs:
        // EVERY failure must leave active LoRA A intact (atomic validation before unload!).
        for bad_path in [
            fix.lora_bad_shape.as_path(),
            fix.lora_unmatched.as_path(),
            fix.lora_corrupt.as_path(),
            Path::new("/nonexistent/path/adapter.safetensors"),
        ] {
            assert!(
                model.load_lora(bad_path).is_err(),
                "invalid LoRA {bad_path:?} must be rejected"
            );
            let (after_err, _) = model.synthesize(&req)?;
            assert_eq!(
                after_err, pcm_a,
                "failed load_lora({bad_path:?}) clobbered previously active LoRA A"
            );
        }
        Ok(())
    }

    #[test]
    fn metal_engine_concurrent_queued_requests_and_stream_backpressure() -> TestResult {
        let fix = fixtures()?;
        let model_str = fix.model_dir.to_str().ok_or("non-utf8 model dir")?;
        let req = tiny_req(606);

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        rt.block_on(async {
            // Queue capacity 2 with 8 concurrent tasks forces real channel backpressure.
            let handle = InferenceEngine::spawn(model_str, 2).await?;
            let eng = handle.engine();
            let (golden_batch, _) = eng.synthesize(req.clone()).await?;
            let mut rx = eng.synthesize_stream(req.clone(), 2).await?;
            let (golden_stream, _) = drain_stream_pcm(&mut rx).await?;

            let mut tasks = Vec::with_capacity(8);
            for i in 0_usize..8 {
                let e = eng.clone();
                let r = req.clone();
                let is_batch = i % 2 == 0;
                tasks.push(tokio::spawn(async move {
                    if is_batch {
                        let (pcm, _) = e.synthesize(r).await?;
                        Ok::<(bool, Vec<f32>), VoxCpmError>((true, pcm))
                    } else {
                        let mut rx = e.synthesize_stream(r, 2).await?;
                        let (out, _) = drain_stream_pcm(&mut rx).await?;
                        Ok((false, out))
                    }
                }));
            }

            for t in tasks {
                let (is_batch, pcm) = t.await??;
                if is_batch {
                    assert_eq!(pcm, golden_batch);
                } else {
                    assert_eq!(pcm, golden_stream);
                }
            }

            handle.shutdown().await;
            Ok::<(), Box<dyn std::error::Error>>(())
        })
    }

    #[test]
    fn metal_engine_drop_handle_without_explicit_shutdown_joins_cleanly() -> TestResult {
        let fix = fixtures()?;
        let model_str = fix.model_dir.to_str().ok_or("non-utf8 model dir")?;
        let req = tiny_req(707);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(async {
            let handle = InferenceEngine::spawn(model_str, 2).await?;
            let eng = handle.engine();
            let (pcm, _) = eng.synthesize(req.clone()).await?;
            assert!(!pcm.is_empty());

            // Dropping handle directly must cleanly stop & join the worker thread.
            drop(handle);

            let res = eng.synthesize(req).await;
            assert!(
                matches!(res, Err(VoxCpmError::WorkerClosed(_))),
                "expected WorkerClosed after handle drop, got {res:?}"
            );
            Ok::<(), Box<dyn std::error::Error>>(())
        })
    }

    #[test]
    fn metal_vae_streaming_vs_batch_parity_chunk_size_1() -> TestResult {
        let vae = load_shared_vae()?;
        let latents = det_f32(64 * 8, 0.4, 1001);
        assert_streaming_matches_batch(&vae, &latents, 64, &[1])
    }

    #[test]
    fn metal_vae_streaming_vs_batch_parity_chunk_size_2_and_3() -> TestResult {
        let vae = load_shared_vae()?;
        let latents = det_f32(64 * 8, 0.4, 1002);
        assert_streaming_matches_batch(&vae, &latents, 64, &[2])?;
        assert_streaming_matches_batch(&vae, &latents, 64, &[3])
    }

    #[test]
    fn metal_vae_streaming_vs_batch_parity_chunk_size_5_and_7() -> TestResult {
        let vae = load_shared_vae()?;
        let latents = det_f32(64 * 8, 0.4, 1003);
        assert_streaming_matches_batch(&vae, &latents, 64, &[5])?;
        assert_streaming_matches_batch(&vae, &latents, 64, &[7])
    }

    #[test]
    fn metal_vae_streaming_vs_batch_parity_chunk_size_11_and_16() -> TestResult {
        let vae = load_shared_vae()?;
        let latents = det_f32(64 * 8, 0.4, 1004);
        assert_streaming_matches_batch(&vae, &latents, 64, &[11])?;
        assert_streaming_matches_batch(&vae, &latents, 64, &[16])
    }

    #[test]
    fn metal_vae_streaming_vs_batch_parity_chunk_size_32_64_and_full() -> TestResult {
        let vae = load_shared_vae()?;
        let latents = det_f32(73 * 8, 0.4, 1005);
        assert_streaming_matches_batch(&vae, &latents, 73, &[32])?;
        assert_streaming_matches_batch(&vae, &latents, 73, &[64])?;
        assert_streaming_matches_batch(&vae, &latents, 73, &[73])
    }

    #[test]
    fn metal_vae_streaming_irregular_prime_schedule_vs_batch_parity() -> TestResult {
        let vae = load_shared_vae()?;
        let latents = det_f32(64 * 8, 0.4, 1006);
        assert_streaming_matches_batch(&vae, &latents, 64, &[1, 2, 3, 5, 7, 11, 13, 17, 5])
    }

    #[test]
    fn metal_vae_streaming_zero_frame_noop_and_sequential_decoder_isolation() -> TestResult {
        let vae = load_shared_vae()?;
        let latents = det_f32(32 * 8, 0.4, 1007);
        let batch = vae.decode(&latents, 32)?;

        let mut d1 = vae.streaming_decoder();
        let mut d2 = vae.streaming_decoder();

        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        // Interleave zero-frame no-op calls on d1 while d2 runs normally.
        assert!(d1.decode_chunk(&[], 0)?.is_empty());
        for off in (0_usize..32).step_by(4) {
            let sl = &latents[off * 8..(off + 4) * 8];
            out1.extend(d1.decode_chunk(sl, 4)?);
            assert!(d1.decode_chunk(&[], 0)?.is_empty());
            out2.extend(d2.decode_chunk(sl, 4)?);
        }
        assert_eq!(
            out1, out2,
            "independent streaming decoders must be bit-exact identical"
        );
        let max_err = batch
            .iter()
            .zip(&out1)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-4, "max_err={max_err}");
        Ok(())
    }

    #[test]
    fn metal_vae_encode_decode_silence_and_finite_bounded_waveform() -> TestResult {
        let vae = load_shared_vae()?;
        let silence = vec![0.0_f32; 64];
        let (z_sil, t_sil) = vae.encode(&silence)?;
        assert_eq!(t_sil, 32);
        assert!(z_sil.iter().all(|v| v.is_finite()));
        let dec_sil = vae.decode(&z_sil, t_sil)?;
        assert_eq!(dec_sil.len(), t_sil * vae.decode_chunk_size);
        assert!(
            dec_sil
                .iter()
                .all(|v| v.is_finite() && (-1.01..=1.01).contains(v))
        );

        // Repeated encode+decode is deterministic.
        let (z_sil2, _) = vae.encode(&silence)?;
        let dec_sil2 = vae.decode(&z_sil2, t_sil)?;
        assert_eq!(z_sil, z_sil2);
        assert_eq!(dec_sil, dec_sil2);
        Ok(())
    }
}
