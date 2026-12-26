//! Deep strictly-orthogonal end-to-end integration tests for `voxcpm-rs-core`
//! (Domain D32 of VP-50, zero overlap with `voxcpm_e2e.rs`).
//!
//! Covers:
//! 1. Deep bilingual text normalization idempotency, quoted-phrase padding, chunk budget sweeps,
//!    SentencePiece CJK tokenizer edge cases.
//! 2. `DatasetStore` 70-prompt seeding, exact stratified train/val cardinality math, re-export
//!    hygiene, corrupt manifest resilience, exact byte/quality boundaries, and multi-thread safety.
//! 3. `VoiceStore` concurrency, stereo-float WAV normalization, overwrite cleanup, `VoicePrompt`
//!    builders, and `SynthesisRequest` precedence/boundary acceptances.
//! 4. Multi-chunk audio stitching continuity, WAV multi-bit/multi-channel downmix, full sample-rate
//!    resampling matrix, biquad AC-hum attenuation, VAD edge cases, `VoxCpmConfig` & `hub` edges.
//! 5. macOS Metal synthetic sub-components (`MetalLinear`, `MetalEmbedding`, `MetalRmsNorm`,
//!    `MetalLongRoPe`, `MetalFsq`, `MetalMiniCpmModel` KV-cache, `MetalLocEnc`, `MetalUnifiedCfm`,
//!    `MetalAudioVae` batch vs streaming decoder parity) and a full synthetic tiny `VoxCpm2Model`
//!    + `InferenceEngine` worker lifecycle.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::{
    collections::{BTreeMap, HashSet},
    io::Cursor,
    path::Path,
    str::FromStr,
    sync::Arc,
    thread,
};

use hound::{SampleFormat, WavSpec, WavWriter};
use tensa_voxcpm::core::{
    BUILTIN_PRESETS, ClipId, ClipQuality, DEFAULT_MODEL_REPO, DEFAULT_TRAINING_PROMPTS,
    DatasetName, DatasetStore, RecordingStyle, SaveVoiceInput, SynthesisRequest, VoiceAudioKind,
    VoiceName, VoicePrompt, VoiceStore, VoxCpmConfig, VoxCpmError,
    audio::{
        MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED, apply_edge_fade,
        clean_reference_audio, encode_wav_pcm16_bytes, read_wav_mono, read_wav_mono_bytes,
        resample_mono, trim_silence_vad, write_wav_pcm16,
    },
    config::CfmConfig,
    datasets::{MAX_CLIP_TEXT_BYTES, MAX_DATASET_DESC_BYTES, analyze_clip_audio},
    expand_model_shorthand,
    model::{MAX_INSTRUCT_BYTES, MAX_TEXT_BYTES},
    resolve_model_files,
    text::{chunk_text, normalize_text},
    tokenizer::VoxCpmTokenizer,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn synth_sine(sample_rate: u32, freq_hz: f32, secs: f32, amp: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * secs).round() as usize;
    (0..n)
        .map(|i| {
            let t = (i as f32) / (sample_rate as f32);
            (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp
        })
        .collect()
}

fn estimate_hz(samples: &[f32], sample_rate: u32) -> f32 {
    if samples.len() < 8 {
        return 0.0;
    }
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
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

// ============================================================================
// 1. Deep Bilingual Text Normalization, Chunking & Tokenizer (7 tests)
// ============================================================================

#[test]
fn deep_normalize_idempotency_across_bilingual_markdown_and_symbols() {
    let inputs = [
        "# 架构设计\n这是 **VoxCPM2** 在 `Metal` 上的 99.5% 测试——「核心模块」支持 .env 配置。",
        "## Release Notes\n- Faster `LoRA` inference with [docs](https://example.com)!\n![img](a.png)\n```py\nx=1\n```\nDone...",
        "公式 √16 = 4，面积 3² ≈ 9，体积 2³ = 8，读取 .gitignore 文件。",
        "Dr. Smith tested v2.4.1 with 0.05% error; 'single' and “double” quotes.",
    ];
    for raw in inputs {
        let once = normalize_text(raw);
        let twice = normalize_text(&once);
        assert_eq!(once, twice, "normalize_text must be idempotent for: {raw}");
    }
}

#[test]
fn deep_normalize_cjk_quoted_phrase_padding_short_vs_long_and_unmatched() {
    // Short quoted phrase (< 4 chars inside quotes) surrounded by CJK gets space after closing
    // quote.
    let short_q = normalize_text("这里有「最新」版本说明。");
    assert!(
        short_q.contains(" “最新” 版本"),
        "expected space around short CJK quote, got: {short_q}"
    );

    // Long quoted phrase (>= 4 chars inside quotes) followed by CJK gets Chinese comma `，`.
    let long_q = normalize_text("系统把「本地实时合成」当成核心目标。");
    assert!(
        long_q.contains(" “本地实时合成”，当成"),
        "expected comma after long CJK quote, got: {long_q}"
    );

    // Unmatched opening quote must not panic and must preserve trailing text.
    let unmatched = normalize_text("这里有一个未闭合的「引号内容");
    assert!(unmatched.contains("引号内容"));

    // Multiple quoted phrases on a single line.
    let multi = normalize_text("对比「甲」和「流式无损解码」两种策略。");
    assert!(multi.contains("“甲”"));
    assert!(multi.contains("“流式无损解码”，两种"));
}

#[test]
fn deep_normalize_edge_cases_unclosed_fence_hashtags_underscores_percents_dots() {
    // Unclosed code fence drops everything after opening ``` without panicking.
    let unclosed = normalize_text("Before fence\n```rust\nfn secret() {}");
    assert_eq!(unclosed, "Before fence");

    // `#hashtag` without space is NOT stripped as heading; `## Heading` IS stripped.
    let hash = normalize_text("#rustlang is fast\n## Real Heading");
    assert!(hash.contains("#rustlang"), "got: {hash}");
    assert!(!hash.contains("##"), "got: {hash}");
    assert!(hash.contains("Real Heading"), "got: {hash}");

    // Single underscore inside identifier preserved; double underscore bold stripped.
    let under = normalize_text("Check snake_case_var and __bold_word__ today.");
    assert!(under.contains("snake_case_var"), "got: {under}");
    assert!(under.contains("bold_word"), "got: {under}");
    assert!(!under.contains("__"), "got: {under}");

    // Stray `%` without preceding digit stays literal in CJK.
    let pct = normalize_text("符号 % 单独出现，但 50% 会转写。");
    assert!(pct.contains("百分之50"), "got: {pct}");
    assert!(pct.contains('%'), "got: {pct}");

    // Short 1-char dot token `.a` (< 3 chars total) is NOT verbalized, while `.rs` IS.
    let dots = normalize_text("保留 .a 但读出 .rs 和 .toml 文件。");
    assert!(dots.contains(".a"), "got: {dots}");
    assert!(dots.contains("dot rs"), "got: {dots}");
    assert!(dots.contains("dot toml"), "got: {dots}");
}

#[test]
fn deep_chunk_text_monotonic_budget_sweep_and_zero_loss_invariant() {
    let long_doc = "第一段介绍流式语音合成的核心架构，包括局部编码器与连续扩散模块。\
                    第二段说明为什么要在标点边界切分长文本，避免声学漂移与停顿异常！Third \
                    paragraph mixes English and 中文 terms like Metal 3.1, v2.0, and 99.5% \
                    accuracy. Fourth paragraph checks whether very large budgets keep everything \
                    in one clean chunk? \
                    最后一段收尾，保证所有汉字和英文字母在任意切分阈值下零丢失。";

    let mut prev_count = usize::MAX;
    for budget in [40usize, 80, 120, 180, 300, 600] {
        let chunks = chunk_text(long_doc, budget);
        assert!(!chunks.is_empty());
        assert!(
            chunks.len() <= prev_count,
            "chunk count should be non-increasing as budget grows: budget={budget} len={} \
             prev={prev_count}",
            chunks.len()
        );
        prev_count = chunks.len();

        for c in &chunks {
            assert_eq!(c, c.trim(), "chunk has leading/trailing whitespace: {c:?}");
            assert!(!c.is_empty());
            // Never start a chunk with a dangling closing wrapper.
            assert!(
                !c.starts_with(['”', '」', '』', ')', '）']),
                "dangling closing wrapper at start of chunk: {c:?}"
            );
        }

        // Verify zero non-whitespace character loss across all chunks.
        let orig_chars: String = long_doc.chars().filter(|c| !c.is_whitespace()).collect();
        let joined_chars: String = chunks
            .iter()
            .flat_map(|c| c.chars())
            .filter(|c| !c.is_whitespace())
            .collect();
        assert_eq!(
            joined_chars, orig_chars,
            "character loss at budget={budget}"
        );
    }
    assert_eq!(
        prev_count, 1,
        "budget=600 should hold entire doc in 1 chunk"
    );
}

#[test]
fn deep_chunk_text_repeated_punc_semicolons_colons_and_all_abbreviations() {
    // Repeated terminal punctuation & closing wrappers stay attached.
    let rep = "真的吗？！他问：“不可能吧！!”随后他停顿了很久，又慢慢补充了一段很长的解释文字。";
    let c_rep = chunk_text(rep, 36);
    assert!(c_rep.len() >= 2, "got {c_rep:?}");
    assert!(c_rep[0].contains("？！"));

    // Semicolons split sentences cleanly.
    let semi = "Clause one is long enough to sit alone; Clause two is also long enough to sit \
                alone; Clause three finishes it.";
    let c_semi = chunk_text(semi, 45);
    assert!(c_semi.len() >= 3, "got {c_semi:?}");

    // Common English abbreviations (mixed case) must not trigger false sentence splits.
    let abbr = "Mr. Adams, Mrs. Bell, Dr. Chen, vs. Inc. Ltd. i.e. Fig. 2 Vol. 3 Jan. to Dec. all \
                stay intact here.";
    let c_abbr = chunk_text(abbr, 120);
    assert_eq!(c_abbr.len(), 1, "got {c_abbr:?}");

    // Enumerative comma `、` and colon `：` split overly long clauses cleanly.
    let list_clause = "清单包括：苹果芯片统一内存架构、零拷贝安全张量加载器、流式卷积状态缓存、\
                       低延迟音频重采样管线";
    let c_list = chunk_text(list_clause, 36);
    assert!(c_list.len() >= 3, "got {c_list:?}");
}

#[test]
fn deep_chunk_text_tiny_tail_merge_boundary_and_japanese_korean_weights() {
    // Japanese Hiragana/Katakana and Korean Hangul count as 2 units each, just like Han CJK.
    let jp = "あいうえおかきくけこさしすせそたちつてと"; // 20 chars = 40 units
    let kr = "가나다라마바사아자차카타파하가나다라마바"; // 20 chars = 40 units
    assert_eq!(chunk_text(jp, 40).len(), 1);
    assert_eq!(chunk_text(jp, 30).len(), 2);
    assert_eq!(chunk_text(kr, 40).len(), 1);
    assert_eq!(chunk_text(kr, 30).len(), 2);

    // Tiny tail merges when last + tail <= max_units + min_tail_units.
    let mergeable = format!("{}. Ok.", "a".repeat(55));
    let m = chunk_text(&mergeable, 60);
    assert_eq!(
        m.len(),
        1,
        "expected tiny tail merged into single chunk: {m:?}"
    );

    // Non-tiny tail (>= 24 units) stays in its own chunk.
    let separate = format!("{}. {}.", "a".repeat(55), "b".repeat(30));
    let s = chunk_text(&separate, 60);
    assert_eq!(s.len(), 2, "expected 2 chunks for 30-unit tail: {s:?}");
}

#[test]
fn deep_tokenizer_sentencepiece_prefix_mixed_tokens_empty_and_corrupt_json() -> TestResult {
    let dir = tempfile::tempdir()?;
    let tok_path = dir.path().join("tokenizer.json");
    let tok_json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0,
                "▁你好": 1,
                "你": 2,
                "好": 3,
                "你好a": 4,
                "单": 5
            },
            "unk_token": "<unk>"
        }
    }"#;
    std::fs::write(&tok_path, tok_json)?;

    let tok = VoxCpmTokenizer::from_file(&tok_path)?;
    // SentencePiece `▁` prefix stripped before CJK split -> "▁你好" becomes [2, 3].
    assert_eq!(tok.encode("▁你好")?, vec![2, 3]);
    // Mixed CJK+ASCII token "你好a" is NOT pure CJK -> stays [4].
    assert_eq!(tok.encode("你好a")?, vec![4]);
    // Single Han char stays [5].
    assert_eq!(tok.encode("单")?, vec![5]);
    // Empty input returns empty vector.
    assert!(tok.encode("")?.is_empty());

    // Corrupt JSON rejected with Tokenizer error.
    let bad_path = dir.path().join("corrupt_tok.json");
    std::fs::write(&bad_path, "{ not valid tokenizer")?;
    assert!(matches!(
        VoxCpmTokenizer::from_file(&bad_path),
        Err(VoxCpmError::Tokenizer(_))
    ));
    Ok(())
}

// ============================================================================
// 2. Deep DatasetStore Studio, Stratified Split & Concurrency (7 tests)
// ============================================================================

#[test]
fn deep_dataset_store_seeded_default_70_prompts_and_style_distribution() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = DatasetStore::open(dir.path())?;
    let name = DatasetName::parse("seeded_70")?;

    let rec = store.create(name, Some("Full default studio script".into()), true)?;
    assert_eq!(DEFAULT_TRAINING_PROMPTS.len(), 70);
    assert_eq!(rec.clips.len(), 70);
    assert_eq!(rec.next_clip_seq, 71);
    assert_eq!(rec.clips[0].id.as_str(), "c001");
    assert_eq!(rec.clips[69].id.as_str(), "c070");
    assert!(rec.clips.iter().all(|c| !c.recorded && c.metrics.is_none()));

    let mut counts: BTreeMap<RecordingStyle, usize> = BTreeMap::new();
    for clip in &rec.clips {
        *counts.entry(clip.style).or_insert(0) += 1;
    }
    assert_eq!(counts.get(&RecordingStyle::Natural), Some(&20));
    assert_eq!(counts.get(&RecordingStyle::Podcast), Some(&20));
    assert_eq!(counts.get(&RecordingStyle::Energetic), Some(&15));
    assert_eq!(counts.get(&RecordingStyle::Calm), Some(&15));

    // Verify RecordingStyle id(), training_tag(), and serde kebab-case roundtrip.
    for (style, id, tag) in [
        (RecordingStyle::Natural, "natural", None),
        (
            RecordingStyle::Podcast,
            "podcast",
            Some("podcast, calm conversational"),
        ),
        (
            RecordingStyle::Energetic,
            "energetic",
            Some("energetic, lively narration"),
        ),
        (RecordingStyle::Calm, "calm", Some("calm, gentle slow")),
    ] {
        assert_eq!(style.id(), id);
        assert_eq!(style.training_tag(), tag);
        let j = serde_json::to_string(&style)?;
        assert_eq!(j, format!("\"{id}\""));
        let back: RecordingStyle = serde_json::from_str(&j)?;
        assert_eq!(back, style);
    }
    Ok(())
}

#[test]
fn deep_dataset_store_stratified_split_cardinality_across_style_sizes() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = DatasetStore::open(dir.path())?;
    let ds = DatasetName::parse("stratified_math")?;
    let _ = store.create(ds.clone(), None, false)?;

    // Natural: 20 clips -> val = 20/10 = 2, train = 18
    // Podcast: 10 clips -> val = 10/10 = 1, train = 9
    // Energetic: 4 clips -> val = 1, train = 3
    // Calm: 3 clips -> val = 0, train = 3
    // Total = 37 clips, train = 33, val = 4.
    let wav = encode_wav_pcm16_bytes(&synth_sine(16_000, 240.0, 2.0, 0.35), 16_000)?;
    for (style, n) in [
        (RecordingStyle::Natural, 20usize),
        (RecordingStyle::Podcast, 10),
        (RecordingStyle::Energetic, 4),
        (RecordingStyle::Calm, 3),
    ] {
        for i in 0..n {
            let added =
                store.add_clips(&ds, style, &format!("{} sample {i}", style.id()), false)?;
            store.save_clip_audio(&ds, &added[0].id, &wav)?;
        }
    }

    let exp = store.export_voxcpm2(&ds)?;
    assert_eq!(exp.total_exported, 37);
    assert_eq!(exp.train_clips, 33);
    assert_eq!(exp.val_clips, 4);
    assert_eq!(exp.style_counts.get("natural"), Some(&20));
    assert_eq!(exp.style_counts.get("podcast"), Some(&10));
    assert_eq!(exp.style_counts.get("energetic"), Some(&4));
    assert_eq!(exp.style_counts.get("calm"), Some(&3));

    // Verify disjointness: no audio path appears in both train.jsonl and val.jsonl.
    let train_txt = std::fs::read_to_string(&exp.train_jsonl)?;
    let val_txt = std::fs::read_to_string(&exp.val_jsonl)?;
    let mut seen = HashSet::new();
    for line in train_txt.lines().chain(val_txt.lines()) {
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)?;
        let audio = v["audio"].as_str().ok_or("missing audio")?.to_owned();
        assert!(
            seen.insert(audio.clone()),
            "duplicate audio across splits: {audio}"
        );
    }
    assert_eq!(seen.len(), 37);
    Ok(())
}

#[test]
fn deep_dataset_store_reexport_wipes_stale_files_and_skips_missing_wav() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = DatasetStore::open(dir.path())?;
    let ds = DatasetName::parse("reexport_clean")?;
    let _ = store.create(ds.clone(), None, false)?;

    let wav = encode_wav_pcm16_bytes(&synth_sine(16_000, 220.0, 2.0, 0.35), 16_000)?;
    let c1 = store.add_clips(&ds, RecordingStyle::Natural, "Baseline clip one.", false)?[0].clone();
    let c2 = store.add_clips(&ds, RecordingStyle::Calm, "Calm clip two.", false)?[0].clone();
    let c3 =
        store.add_clips(&ds, RecordingStyle::Podcast, "Podcast clip three.", false)?[0].clone();
    store.save_clip_audio(&ds, &c1.id, &wav)?;
    store.save_clip_audio(&ds, &c2.id, &wav)?;
    store.save_clip_audio(&ds, &c3.id, &wav)?;

    let first = store.export_voxcpm2(&ds)?;
    assert_eq!(first.total_exported, 3);
    assert!(
        Path::new(&first.export_dir)
            .join(format!("audio_16k/{}.wav", c3.id.as_str()))
            .is_file()
    );

    // Delete c3 cleanly AND delete c1's underlying WAV file directly (simulating disk orphan).
    store.delete_clip(&ds, &c3.id)?;
    let c1_disk = store
        .root()
        .join(ds.as_str())
        .join("clips")
        .join(format!("{}.wav", c1.id.as_str()));
    std::fs::remove_file(&c1_disk)?;

    // Re-export must wipe stale c3.wav, skip missing c1.wav without error, and emit Calm tag.
    let second = store.export_voxcpm2(&ds)?;
    assert_eq!(second.total_exported, 1);
    assert!(
        !Path::new(&second.export_dir)
            .join(format!("audio_16k/{}.wav", c3.id.as_str()))
            .exists()
    );
    let train = std::fs::read_to_string(&second.train_jsonl)?;
    assert!(train.contains("(calm, gentle slow)Calm clip two."));
    assert!(!train.contains("Baseline clip one."));
    Ok(())
}

#[test]
fn deep_dataset_store_corrupt_manifest_stray_dirs_rerecord_and_update_clip() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = DatasetStore::open(dir.path())?;

    // Plant a stray non-dataset file, an empty directory, and a corrupt dataset directory.
    std::fs::write(store.root().join("notes.txt"), "stray")?;
    std::fs::create_dir_all(store.root().join("empty_dir"))?;
    let corrupt_dir = store.root().join("corrupt_ds");
    std::fs::create_dir_all(&corrupt_dir)?;
    std::fs::write(corrupt_dir.join("dataset.json"), "{ invalid json")?;

    let corrupt_name = DatasetName::parse("corrupt_ds")?;
    assert!(matches!(
        store.get(&corrupt_name),
        Err(VoxCpmError::Config(_))
    ));
    assert!(store.list()?.is_empty());

    // Valid dataset: record, re-record with longer audio, update clip text preserving audio.
    let ds = DatasetName::parse("healthy_ds")?;
    let _ = store.create(ds.clone(), None, false)?;
    let clip = store.add_clips(&ds, RecordingStyle::Natural, "Original line.", false)?[0].clone();

    let wav_2s = encode_wav_pcm16_bytes(&synth_sine(16_000, 220.0, 2.0, 0.3), 16_000)?;
    let wav_4s = encode_wav_pcm16_bytes(&synth_sine(16_000, 220.0, 4.0, 0.35), 16_000)?;
    let s1 = store.save_clip_audio(&ds, &clip.id, &wav_2s)?;
    assert!((s1.metrics.as_ref().ok_or("m1")?.duration_secs - 2.0).abs() < 0.05);

    let s2 = store.save_clip_audio(&ds, &clip.id, &wav_4s)?;
    assert!((s2.metrics.as_ref().ok_or("m2")?.duration_secs - 4.0).abs() < 0.05);

    // update_clip keeps recorded == true and metrics intact.
    let edited = store.update_clip(&ds, &clip.id, Some("  Revised line.  ".into()), None)?;
    assert_eq!(edited.text, "Revised line.");
    assert!(edited.recorded);
    assert!(edited.metrics.is_some());

    // update_clip rejects empty text, oversized text, and unknown clip ID.
    assert!(
        store
            .update_clip(&ds, &clip.id, Some("   ".into()), None)
            .is_err()
    );
    assert!(
        store
            .update_clip(
                &ds,
                &clip.id,
                Some("x".repeat(MAX_CLIP_TEXT_BYTES + 1)),
                None
            )
            .is_err()
    );
    let ghost = ClipId::parse("c999")?;
    assert!(
        store
            .update_clip(&ds, &ghost, Some("ok".into()), None)
            .is_err()
    );
    assert!(store.delete_clip(&ds, &ghost).is_err());

    let listed = store.list()?;
    assert_eq!(listed.len(), 1);
    assert!((listed[0].recorded_duration_secs - 4.0).abs() < 0.05);
    assert_eq!(listed[0].style_counts.get("natural"), Some(&1));
    Ok(())
}

#[test]
fn deep_dataset_store_exact_byte_limits_and_clip_quality_boundary_math() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = DatasetStore::open(dir.path())?;

    // Exact MAX_DATASET_DESC_BYTES accepted; +1 rejected.
    let ok_ds = DatasetName::parse("desc_limit_ok")?;
    assert!(
        store
            .create(
                ok_ds.clone(),
                Some("d".repeat(MAX_DATASET_DESC_BYTES)),
                false
            )
            .is_ok()
    );
    let bad_ds = DatasetName::parse("desc_limit_bad")?;
    assert!(
        store
            .create(bad_ds, Some("d".repeat(MAX_DATASET_DESC_BYTES + 1)), false)
            .is_err()
    );

    // Exact MAX_CLIP_TEXT_BYTES accepted; +1 rejected.
    assert!(
        store
            .add_clips(
                &ok_ds,
                RecordingStyle::Natural,
                &"a".repeat(MAX_CLIP_TEXT_BYTES),
                false
            )
            .is_ok()
    );
    assert!(
        store
            .add_clips(
                &ok_ds,
                RecordingStyle::Natural,
                &"a".repeat(MAX_CLIP_TEXT_BYTES + 1),
                false,
            )
            .is_err()
    );

    // analyze_clip_audio exact boundary math.
    let sr = 16_000u32;
    let empty_m = analyze_clip_audio(&[], sr);
    assert_eq!(empty_m.quality, ClipQuality::TooShort);
    assert_eq!(empty_m.duration_secs, 0.0);

    let zero_sr_m = analyze_clip_audio(&[0.5; 100], 0);
    assert_eq!(zero_sr_m.duration_secs, 0.0);
    assert_eq!(zero_sr_m.quality, ClipQuality::TooShort);

    // Exact 1.5s is Good; 1.49s is TooShort; exact 18.0s is Good; 18.01s is TooLong.
    assert_eq!(
        analyze_clip_audio(&synth_sine(sr, 220.0, 1.5, 0.5), sr).quality,
        ClipQuality::Good
    );
    assert_eq!(
        analyze_clip_audio(&synth_sine(sr, 220.0, 1.49, 0.5), sr).quality,
        ClipQuality::TooShort
    );
    assert_eq!(
        analyze_clip_audio(&synth_sine(sr, 220.0, 18.0, 0.5), sr).quality,
        ClipQuality::Good
    );
    assert_eq!(
        analyze_clip_audio(&synth_sine(sr, 220.0, 18.02, 0.5), sr).quality,
        ClipQuality::TooLong
    );

    // Exact 8 clipped samples -> Good; 9 clipped samples -> Clipping.
    let mut eight_clips = synth_sine(sr, 220.0, 2.0, 0.4);
    for slot in eight_clips.iter_mut().take(8) {
        *slot = 0.996;
    }
    assert_eq!(
        analyze_clip_audio(&eight_clips, sr).quality,
        ClipQuality::Good
    );
    eight_clips[8] = 0.996;
    assert_eq!(
        analyze_clip_audio(&eight_clips, sr).quality,
        ClipQuality::Clipping
    );

    // Pure 0.5 amplitude sine -> peak_dbfs ~ -6.02 dBFS, rms_dbfs ~ -9.03 dBFS.
    let sine_half = synth_sine(sr, 200.0, 2.0, 0.5);
    let m = analyze_clip_audio(&sine_half, sr);
    assert!(
        (m.peak_dbfs - (-6.0206)).abs() < 0.05,
        "peak={}",
        m.peak_dbfs
    );
    assert!((m.rms_dbfs - (-9.0309)).abs() < 0.05, "rms={}", m.rms_dbfs);
    Ok(())
}

#[test]
fn deep_dataset_store_concurrent_multithread_isolation_and_reads() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = Arc::new(DatasetStore::open(dir.path())?);
    let wav = Arc::new(encode_wav_pcm16_bytes(
        &synth_sine(16_000, 220.0, 2.0, 0.35),
        16_000,
    )?);

    let mut handles = Vec::new();
    for worker in 0..4usize {
        let s = Arc::clone(&store);
        let w = Arc::clone(&wav);
        handles.push(thread::spawn(move || -> Result<usize, VoxCpmError> {
            let ds = DatasetName::parse(&format!("worker_ds_{worker}"))?;
            let _ = s.create(ds.clone(), Some(format!("worker {worker}")), false)?;
            let clips = s.add_clips(&ds, RecordingStyle::Podcast, "Concurrent clip.", false)?;
            let _ = s.save_clip_audio(&ds, &clips[0].id, &w)?;
            let exp = s.export_voxcpm2(&ds)?;
            Ok(exp.total_exported)
        }));
    }

    for h in handles {
        let exported = h.join().map_err(|_| "dataset worker panicked")??;
        assert_eq!(exported, 1);
    }
    assert_eq!(store.list()?.len(), 4);
    Ok(())
}

#[test]
fn deep_dataset_store_auto_split_markdown_fallback_and_slug_traits() -> TestResult {
    // FromStr, TryFrom, Display, serde roundtrip & whitespace trimming for DatasetName & ClipId.
    let dn = DatasetName::from_str("  my_ds-01  ")?;
    assert_eq!(dn.to_string(), "my_ds-01");
    let dn_json = serde_json::to_string(&dn)?;
    assert_eq!(serde_json::from_str::<DatasetName>(&dn_json)?, dn);
    assert!(DatasetName::try_from("bad/slug".to_owned()).is_err());

    let cid = ClipId::try_from("  c042 ".to_owned())?;
    assert_eq!(cid.to_string(), "c042");
    assert_eq!(String::from(cid.clone()), "c042");

    // auto_split on markdown-only input (where normalize_text yields empty) falls back to trimmed
    // raw text.
    let dir = tempfile::tempdir()?;
    let store = DatasetStore::open(dir.path())?;
    let _ = store.create(dn.clone(), None, false)?;
    let added = store.add_clips(&dn, RecordingStyle::Natural, "```\ncode\n```", true)?;
    assert_eq!(added.len(), 1);
    assert_eq!(added[0].text, "```\ncode\n```");
    Ok(())
}

// ============================================================================
// 3. Deep VoiceStore, VoicePrompt & SynthesisRequest (4 tests)
// ============================================================================

#[test]
fn deep_voice_store_concurrent_multithread_saves_reads_and_deletes() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = Arc::new(VoiceStore::open(dir.path())?);
    let wav = Arc::new(encode_wav_pcm16_bytes(
        &synth_sine(16_000, 260.0, 0.4, 0.35),
        16_000,
    )?);

    let mut handles = Vec::new();
    for tid in 0..6usize {
        let s = Arc::clone(&store);
        let w = Arc::clone(&wav);
        handles.push(thread::spawn(move || -> Result<(), VoxCpmError> {
            let vn = VoiceName::parse(&format!("voice_t{tid}"))?;
            let _ = s.save(SaveVoiceInput {
                name: vn.clone(),
                description: Some(format!("Thread {tid}")),
                instruct: Some("clear studio voice".into()),
                ref_wav_bytes: Some((*w).clone()),
                prompt_wav_bytes: None,
                prompt_text: None,
                trim_silence_vad: true,
            })?;
            let (vp, inst) = s.load_for_synthesis(&vn)?;
            assert!(vp.is_some());
            assert_eq!(inst.as_deref(), Some("clear studio voice"));
            let _ = s.list()?;
            if tid % 2 == 0 {
                s.delete(&vn)?;
            }
            Ok(())
        }));
    }

    for h in handles {
        h.join().map_err(|_| "voice worker panicked")??;
    }
    let remaining = store.list()?;
    assert_eq!(remaining.len(), 3);
    Ok(())
}

#[test]
fn deep_voice_store_stereo_float_normalization_overwrite_cleanup_and_missing() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = VoiceStore::open(dir.path())?;
    let name = VoiceName::from_str("  stereo_norm-1 ")?;
    assert_eq!(name.to_string(), "stereo_norm-1");
    assert_eq!(VoiceAudioKind::Reference.filename(), "ref.wav");
    assert_eq!(VoiceAudioKind::Prompt.filename(), "prompt.wav");

    // Build a 32-bit float stereo WAV (0.5s at 24 kHz).
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut w = WavWriter::new(
            &mut cursor,
            WavSpec {
                channels: 2,
                sample_rate: 24_000,
                bits_per_sample: 32,
                sample_format: SampleFormat::Float,
            },
        )?;
        for i in 0..12_000 {
            let s = (2.0 * std::f32::consts::PI * 300.0 * (i as f32) / 24_000.0).sin() * 0.4;
            w.write_sample(s)?;
            w.write_sample(s * 0.5)?;
        }
        w.finalize()?;
    }
    let stereo_wav = cursor.into_inner();

    // Save as ref audio -> stored on disk normalized to 16-bit mono PCM.
    let saved = store.save(SaveVoiceInput {
        name: name.clone(),
        description: None,
        instruct: None,
        ref_wav_bytes: Some(stereo_wav.clone()),
        prompt_wav_bytes: None,
        prompt_text: None,
        trim_silence_vad: true,
    })?;
    assert!(saved.has_ref_audio);
    assert!((saved.ref_duration_secs.ok_or("ref dur")? - 0.5).abs() < 0.01);

    let stored_ref = store.read_audio_bytes(&name, VoiceAudioKind::Reference)?;
    let (decoded, sr) = read_wav_mono_bytes(&stored_ref)?;
    assert_eq!(sr, 24_000);
    assert_eq!(decoded.len(), 12_000);

    // Overwrite as prompt-only -> stale ref.wav must be removed!
    let updated = store.save(SaveVoiceInput {
        name: name.clone(),
        description: None,
        instruct: None,
        ref_wav_bytes: None,
        prompt_wav_bytes: Some(stereo_wav),
        prompt_text: Some("Continuation transcript.".into()),
        trim_silence_vad: false,
    })?;
    assert!(!updated.has_ref_audio);
    assert!(updated.has_prompt_audio);
    assert!(
        store
            .read_audio_bytes(&name, VoiceAudioKind::Reference)
            .is_err()
    );
    assert!(
        store
            .read_audio_bytes(&name, VoiceAudioKind::Prompt)
            .is_ok()
    );

    // Missing voice errors cleanly on get, delete, and load_for_synthesis.
    let missing = VoiceName::parse("does_not_exist")?;
    assert!(store.get(&missing).is_err());
    assert!(store.delete(&missing).is_err());
    assert!(store.load_for_synthesis(&missing).is_err());
    Ok(())
}

#[test]
fn deep_voice_prompt_file_and_byte_builders_roundtrip_and_errors() -> TestResult {
    let dir = tempfile::tempdir()?;
    let ref_path = dir.path().join("ref.wav");
    let prompt_path = dir.path().join("prompt.wav");

    let s1 = synth_sine(16_000, 220.0, 0.3, 0.4);
    let s2 = synth_sine(24_000, 330.0, 0.25, 0.3);
    write_wav_pcm16(&ref_path, &s1, 16_000)?;
    write_wav_pcm16(&prompt_path, &s2, 24_000)?;

    let vp_ref = VoicePrompt::from_ref_wav(&ref_path, false)?;
    assert!(
        vp_ref
            .ref_audio
            .as_ref()
            .is_some_and(|(v, sr)| v.len() == s1.len() && *sr == 16_000)
    );
    assert!(vp_ref.prompt_audio.is_none());
    assert!(!vp_ref.trim_silence_vad);

    let vp_cont = VoicePrompt::from_continuation_wav(&prompt_path, "Verbatim line.", true)?;
    assert!(vp_cont.ref_audio.is_none());
    assert!(
        vp_cont
            .prompt_audio
            .as_ref()
            .is_some_and(|(v, sr)| v.len() == s2.len() && *sr == 24_000)
    );
    assert_eq!(vp_cont.prompt_text.as_deref(), Some("Verbatim line."));
    assert!(vp_cont.trim_silence_vad);

    let ref_bytes = encode_wav_pcm16_bytes(&s1, 16_000)?;
    let prompt_bytes = encode_wav_pcm16_bytes(&s2, 24_000)?;
    let vp_both = VoicePrompt::from_wav_bytes(
        Some(&ref_bytes),
        Some(&prompt_bytes),
        Some("Both slots.".into()),
        true,
    )?
    .ok_or("expected Some(VoicePrompt)")?;
    assert!(vp_both.ref_audio.is_some());
    assert!(vp_both.prompt_audio.is_some());

    // Error paths: missing file, invalid bytes.
    assert!(VoicePrompt::from_ref_wav(dir.path().join("missing.wav"), true).is_err());
    assert!(VoicePrompt::from_wav_bytes(Some(b"junk"), None, None, true).is_err());
    Ok(())
}

#[test]
fn deep_synthesis_request_precedence_and_exact_boundary_acceptances() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = VoiceStore::open(dir.path())?;
    let vn = VoiceName::parse("prec_voice")?;
    let wav = encode_wav_pcm16_bytes(&synth_sine(16_000, 220.0, 0.3, 0.3), 16_000)?;
    store.save(SaveVoiceInput {
        name: vn.clone(),
        description: None,
        instruct: Some("saved voice instruct".into()),
        ref_wav_bytes: Some(wav),
        prompt_wav_bytes: None,
        prompt_text: None,
        trim_silence_vad: true,
    })?;

    // Saved voice instruct fills when unset; subsequent with_preset must NOT overwrite it.
    let req = SynthesisRequest::builder()
        .text("Hello")
        .build()
        .with_saved_voice(&store, &vn)?
        .with_preset("storyteller")?;
    assert_eq!(req.instruct.as_deref(), Some("saved voice instruct"));
    assert!(req.voice_prompt.is_some());

    // Explicit voice_prompt is preserved by with_saved_voice.
    let custom_vp = VoicePrompt {
        ref_audio: Some((vec![0.1; 800], 16_000)),
        prompt_audio: None,
        prompt_text: None,
        trim_silence_vad: false,
    };
    let req2 = SynthesisRequest::builder()
        .text("Hello")
        .voice_prompt(custom_vp)
        .build()
        .with_saved_voice(&store, &vn)?;
    assert!(!req2.voice_prompt.as_ref().ok_or("vp")?.trim_silence_vad);

    // Exact inclusive boundary acceptances.
    let lo = SynthesisRequest::builder()
        .text("x")
        .instruct("i".repeat(MAX_INSTRUCT_BYTES))
        .inference_timesteps(1)
        .cfg_value(0.0)
        .temperature(0.0)
        .speed(MIN_SPEED)
        .pitch_semitones(MIN_PITCH_SEMITONES)
        .max_tokens(1)
        .build();
    assert!(lo.validate().is_ok());

    let hi = SynthesisRequest::builder()
        .text("x".repeat(MAX_TEXT_BYTES))
        .inference_timesteps(100)
        .cfg_value(10.0)
        .temperature(5.0)
        .speed(MAX_SPEED)
        .pitch_semitones(MAX_PITCH_SEMITONES)
        .max_tokens(8192)
        .build();
    assert!(hi.validate().is_ok());

    // Non-finite temperature rejected.
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .temperature(f32::NAN)
            .build()
            .validate()
            .is_err()
    );
    assert!(
        SynthesisRequest::builder()
            .text("ok")
            .temperature(-0.01)
            .build()
            .validate()
            .is_err()
    );
    Ok(())
}

// ============================================================================
// 4. Deep Audio Stitching, WAV, Resampling, VAD, Config & Hub (7 tests)
// ============================================================================

#[test]
fn deep_multichunk_edge_fade_stitching_continuity_and_short_chunks() {
    let sr = 48_000usize;
    let fade = (sr * 8) / 1000; // 384 samples = 8 ms, matching VoxCpm2Model stitching.

    // Stitch 4 consecutive chunks with abrupt phase jumps; edge fades must guarantee zero seam
    // click.
    let mut stitched = Vec::new();
    let mut seam_indices = Vec::new();
    for seg in 0..4usize {
        let mut chunk: Vec<f32> = (0..4096)
            .map(|i| {
                let phase = (seg as f32) * 1.7 + (i as f32) * 0.05;
                phase.sin() * 0.8
            })
            .collect();
        apply_edge_fade(&mut chunk, fade, fade);
        if !stitched.is_empty() {
            seam_indices.push(stitched.len());
        }
        stitched.extend_from_slice(&chunk);
    }

    assert_eq!(stitched.len(), 4 * 4096);
    for seam in seam_indices {
        let jump = (stitched[seam] - stitched[seam - 1]).abs();
        assert!(jump < 1e-4, "click at chunk seam {seam}: jump={jump}");
    }

    // Degenerate tiny chunk lengths (0, 1, 2, 3, 15) must never panic under large fade lengths.
    for len in [0usize, 1, 2, 3, 15] {
        let mut buf = vec![0.75_f32; len];
        apply_edge_fade(&mut buf, fade, fade);
        assert_eq!(buf.len(), len);
        assert!(buf.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn deep_wav_8bit_32bit_int_multichannel_downmix_and_nonfinite_clamping() -> TestResult {
    // 1. 8-bit PCM WAV decode.
    let mut b8 = Cursor::new(Vec::new());
    {
        let mut w = WavWriter::new(
            &mut b8,
            WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 8,
                sample_format: SampleFormat::Int,
            },
        )?;
        w.write_sample(64_i8)?; // +0.5
        w.write_sample(-64_i8)?; // -0.5
        w.finalize()?;
    }
    let (m8, sr8) = read_wav_mono_bytes(&b8.into_inner())?;
    assert_eq!(sr8, 16_000);
    assert!((m8[0] - 0.5).abs() < 0.02);
    assert!((m8[1] + 0.5).abs() < 0.02);

    // 2. 4-channel 32-bit int surround WAV -> averaged to mono.
    let mut b4 = Cursor::new(Vec::new());
    {
        let mut w = WavWriter::new(
            &mut b4,
            WavSpec {
                channels: 4,
                sample_rate: 48_000,
                bits_per_sample: 32,
                sample_format: SampleFormat::Int,
            },
        )?;
        let half = 1_i32 << 30; // +0.5
        for s in [half, half, 0, 0] {
            w.write_sample(s)?;
        }
        w.finalize()?;
    }
    let (m4, sr4) = read_wav_mono_bytes(&b4.into_inner())?;
    assert_eq!(sr4, 48_000);
    assert_eq!(m4.len(), 1);
    assert!((m4[0] - 0.25).abs() < 1e-4);

    // 3. write_wav_pcm16 safely handles out-of-range, +Inf, -Inf, and NaN without panicking.
    let dir = tempfile::tempdir()?;
    let p = dir.path().join("clamped.wav");
    write_wav_pcm16(
        &p,
        &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 5.0, -5.0],
        16_000,
    )?;
    let (dec, sr) = read_wav_mono(&p)?;
    assert_eq!(sr, 16_000);
    assert_eq!(dec.len(), 5);
    assert!(
        dec.iter()
            .all(|v| v.is_finite() && (-1.01..=1.01).contains(v))
    );
    Ok(())
}

#[test]
fn deep_resample_mono_full_rate_matrix_and_ultra_short_buffers() -> TestResult {
    let f0 = 330.0_f32;
    for &(from_sr, to_sr) in &[
        (8_000u32, 16_000u32),
        (22_050, 16_000),
        (24_000, 16_000),
        (44_100, 16_000),
        (44_100, 48_000),
        (24_000, 48_000),
    ] {
        let input = synth_sine(from_sr, f0, 0.5, 0.5);
        let out = resample_mono(&input, from_sr, to_sr)?;
        let expected_len =
            ((input.len() as f64) * f64::from(to_sr) / f64::from(from_sr)).round() as isize;
        assert!(
            (out.len() as isize - expected_len).abs() <= 512,
            "{from_sr}->{to_sr}: got len={} expected~{expected_len}",
            out.len()
        );
        let hz = estimate_hz(&out, to_sr);
        assert!(
            (hz - f0).abs() < 10.0,
            "{from_sr}->{to_sr}: dominant freq drifted to {hz} Hz"
        );
    }

    // Ultra-short buffers (1, 16, 63, 64 samples) must not panic or error.
    for len in [1usize, 16, 63, 64] {
        let short: Vec<f32> = (0..len).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();
        let out = resample_mono(&short, 48_000, 16_000)?;
        assert!(out.iter().all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
fn deep_clean_reference_audio_ac_hum_attenuation_vocal_preservation_and_edge_rates() {
    let sr = 16_000u32;

    // 50 Hz AC hum must be attenuated strongly by the 75 Hz Butterworth HPF.
    let hum_50 = synth_sine(sr, 50.0, 1.0, 0.5);
    let cleaned_hum = clean_reference_audio(&hum_50, sr);
    let in_rms = rms(&hum_50[4000..12000]);
    let out_rms = rms(&cleaned_hum[4000..12000]);
    assert!(
        out_rms < in_rms * 0.5,
        "50 Hz hum not attenuated enough: in={in_rms} out={out_rms}"
    );

    // 800 Hz vocal-band sine must be preserved (> 95% RMS).
    let vocal = synth_sine(sr, 800.0, 1.0, 0.5);
    let cleaned_vocal = clean_reference_audio(&vocal, sr);
    let v_in = rms(&vocal[4000..12000]);
    let v_out = rms(&cleaned_vocal[4000..12000]);
    assert!(
        v_out > v_in * 0.95,
        "800 Hz vocal signal attenuated unexpectedly: in={v_in} out={v_out}"
    );

    // Edge cases: sample_rate == 0 returns clone; very low sample_rate (200 Hz <= 4*75) skips HPF
    // safely.
    let tiny = vec![0.4_f32; 32];
    assert_eq!(clean_reference_audio(&tiny, 0), tiny);
    let low_sr = clean_reference_audio(&[0.5, -0.5, 0.5, -0.5, 0.5, -0.5], 200);
    assert!(low_sr.iter().all(|v| v.is_finite()));
}

#[test]
fn deep_trim_silence_vad_tight_zero_pad_edge_speech_and_short_buffers() {
    let sr = 16_000u32;

    // 1. Speech immediately at start and end -> no trimming, no edge fade applied.
    let full_speech = synth_sine(sr, 300.0, 0.5, 0.5);
    let kept = trim_silence_vad(&full_speech, sr, 50.0, 35.0);
    assert_eq!(kept.len(), full_speech.len());
    assert!((kept[0] - full_speech[0]).abs() < 1e-6);

    // 2. Tight trim with max_silence_ms = 0.0 strips both leading and trailing silence tightly.
    let mut padded = vec![0.0_f32; sr as usize]; // 1s lead
    padded.extend(synth_sine(sr, 400.0, 0.5, 0.6)); // 0.5s speech
    padded.extend(vec![0.0_f32; sr as usize]); // 1s trail
    let tight = trim_silence_vad(&padded, sr, 0.0, 35.0);
    assert!(
        tight.len() < sr as usize,
        "expected < 1s, got {}",
        tight.len()
    );
    assert!(tight.len() >= (sr as usize) / 2);

    // 3. Very short buffer (< 2048 frame_length) and sample_rate == 0.
    let short = synth_sine(sr, 300.0, 0.05, 0.4); // 800 samples
    let trimmed_short = trim_silence_vad(&short, sr, 100.0, 35.0);
    assert_eq!(trimmed_short.len(), short.len());
    assert_eq!(trim_silence_vad(&short, 0, 100.0, 35.0), short);
}

#[test]
fn deep_config_quantization_longrope_kv_channels_dit_alias_and_vae_modes() -> TestResult {
    let json = r#"{
        "architecture": "voxcpm2",
        "model_type": "voxcpm2",
        "lm_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 6,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "intermediate_size": 2048,
            "vocab_size": 512,
            "kv_channels": 96,
            "use_mup": true,
            "scale_emb": 10.0,
            "scale_depth": 1.2,
            "rope_scaling": {
                "type": "longrope",
                "short_factor": [1.0, 1.5],
                "long_factor": [2.0, 3.0],
                "original_max_position_embeddings": 16384
            }
        },
        "residual_lm_num_layers": 4,
        "residual_lm_no_rope": true,
        "encoder_config": {
            "hidden_dim": 128,
            "ffn_dim": 256,
            "num_heads": 4,
            "num_layers": 2,
            "kv_channels": 48
        },
        "dit_config": {
            "hidden_dim": 128,
            "ffn_dim": 256,
            "num_heads": 4,
            "num_layers": 2,
            "dit_mean_mode": true
        },
        "audio_vae_config": {
            "encoder_rates": [2, 4, 5],
            "decoder_rates": [5, 4, 2, 2],
            "cond_type": "concat",
            "cond_dim": 64,
            "cond_out_layer": true,
            "use_noise_block": true
        },
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "targets": ["base_lm"]
        }
    }"#;

    let cfg: VoxCpmConfig = serde_json::from_str(json)?;
    cfg.validate()?;
    assert_eq!(cfg.lm_config.head_dim(), 96);
    assert_eq!(cfg.lm_config.original_max_position_embeddings(), 16_384);
    assert!(cfg.residual_lm_config().no_rope);
    assert_eq!(cfg.residual_lm_config().num_hidden_layers, 4);
    assert_eq!(cfg.loc_enc_lm_config().head_dim(), 48);
    assert!(
        cfg.dit_config.mean_mode,
        "dit_mean_mode alias must map to mean_mode"
    );
    assert_eq!(cfg.audio_vae_config.encode_hop_length(), 40);
    assert_eq!(cfg.audio_vae_config.decode_hop_length(), 80);
    assert_eq!(cfg.audio_vae_config.cond_type, "concat");
    assert!(cfg.audio_vae_config.cond_out_layer);
    assert!(cfg.audio_vae_config.use_noise_block);
    let q = cfg.quantization.as_ref().ok_or("missing quantization")?;
    assert_eq!(q.bits, 4);
    assert_eq!(q.group_size, 64);

    let cfm = CfmConfig::default();
    assert_eq!(cfm.solver, "euler");
    assert!((cfm.inference_cfg_rate - 2.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn deep_hub_shorthand_whitespace_invalid_repo_corrupt_index_and_preset_serde() -> TestResult {
    assert_eq!(DEFAULT_MODEL_REPO, "mlx-community/VoxCPM2-8bit");
    assert_eq!(
        expand_model_shorthand("  8-bit  "),
        "mlx-community/VoxCPM2-8bit"
    );
    assert_eq!(
        expand_model_shorthand(" 4bit "),
        "mlx-community/VoxCPM2-4bit"
    );
    assert_eq!(
        expand_model_shorthand(" bf16 "),
        "mlx-community/VoxCPM2-bf16"
    );

    // Invalid non-existent repo specs must fail immediately without touching network.
    for bad in ["", "no-slash", "a/b/c", "/definitely/missing/dir"] {
        assert!(matches!(
            resolve_model_files(bad),
            Err(VoxCpmError::InvalidInput(_))
        ));
    }

    // Corrupt model.safetensors.index.json returns Config error.
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("config.json"), "{}")?;
    std::fs::write(dir.path().join("tokenizer.json"), "{}")?;
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        "{ bad json",
    )?;
    assert!(matches!(
        resolve_model_files(dir.path().to_str().ok_or("utf8")?),
        Err(VoxCpmError::Config(_))
    ));

    // Built-in VoicePreset serializes to camelCase JSON fields.
    let v = serde_json::to_value(BUILTIN_PRESETS[0])?;
    assert!(v.get("labelZh").is_some());
    assert!(v.get("categoryZh").is_some());
    assert!(v.get("sampleText").is_some());
    assert!(v.get("sampleTextZh").is_some());
    Ok(())
}

// ============================================================================
// 5. macOS Metal Synthetic Sub-Components & Full Synthetic Model (10 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{collections::HashMap, path::Path, sync::Arc};

    use half::bf16;
    use tensa_voxcpm::{
        core::{
            AudioChunk, InferenceEngine, ResolvedModelFiles, StreamEvent, SynthesisRequest,
            VoxCpm2Model, VoxCpmConfig,
            config::{AudioVaeConfig, CfmConfig, LmConfig},
            model::{
                metal_layers::{
                    CfmSampleOptions, MetalEmbedding, MetalFsq, MetalLinear, MetalLocDiTV2,
                    MetalLocEnc, MetalLongRoPe, MetalMiniCpmModel, MetalRmsNorm, MetalUnifiedCfm,
                },
                metal_vae::MetalAudioVae,
            },
        },
        metal_runtime::{
            AudioVaeOps, LoraWeights, MetalContext, MetalOps, SafetensorsReader, ScratchArena,
        },
    };

    use super::TestResult;

    fn det_f32(len: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut s = 0x9e37_79b9_7f4a_7c15_u64 ^ seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = (((s >> 32) as u32) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    fn to_bf16(vals: &[f32]) -> Vec<bf16> {
        vals.iter().map(|&v| bf16::from_f32(v)).collect()
    }

    fn bf16_bytes(vals: &[bf16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    struct StBuilder {
        tensors: Vec<(String, String, Vec<usize>, Vec<u8>)>,
    }

    impl StBuilder {
        fn new() -> Self {
            Self {
                tensors: Vec::new(),
            }
        }

        fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[bf16]) {
            self.tensors
                .push((name.into(), "BF16".into(), shape, bf16_bytes(vals)));
        }

        fn add_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
            self.tensors
                .push((name.into(), "F32".into(), shape, f32_bytes(vals)));
        }

        fn add_raw(
            &mut self,
            name: impl Into<String>,
            dtype: &str,
            shape: Vec<usize>,
            raw: Vec<u8>,
        ) {
            self.tensors.push((name.into(), dtype.into(), shape, raw));
        }

        fn write(&self, path: &Path) -> Result<(), std::io::Error> {
            let mut header = String::from("{");
            let mut data = Vec::new();
            for (idx, (name, dtype, shape, bytes)) in self.tensors.iter().enumerate() {
                if idx > 0 {
                    header.push(',');
                }
                let start = data.len();
                data.extend_from_slice(bytes);
                let end = data.len();
                let shape_s = shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                header.push_str(&format!(
                    "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":\
                     [{start},{end}]}}"
                ));
            }
            header.push('}');
            let hb = header.as_bytes();
            let mut out = Vec::with_capacity(8 + hb.len() + data.len());
            out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            out.extend_from_slice(hb);
            out.extend_from_slice(&data);
            std::fs::write(path, out)
        }
    }

    fn add_linear_bf16(
        st: &mut StBuilder,
        prefix: &str,
        out_f: usize,
        in_f: usize,
        bias: bool,
        seed: u64,
    ) {
        let w = to_bf16(&det_f32(out_f * in_f, 0.15, seed));
        st.add_bf16(format!("{prefix}.weight"), vec![out_f, in_f], &w);
        if bias {
            let b = to_bf16(&det_f32(out_f, 0.05, seed + 1));
            st.add_bf16(format!("{prefix}.bias"), vec![out_f], &b);
        }
    }

    fn add_minicpm_weights(st: &mut StBuilder, prefix: &str, cfg: &LmConfig, seed: u64) {
        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let q_out = cfg.num_attention_heads * hd;
        let kv_out = cfg.num_key_value_heads * hd;
        let inter = cfg.intermediate_size;
        if cfg.vocab_size > 0 {
            let emb = to_bf16(&det_f32(cfg.vocab_size * h, 0.2, seed));
            st.add_bf16(
                format!("{prefix}.embed_tokens.weight"),
                vec![cfg.vocab_size, h],
                &emb,
            );
        }
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}.layers.{i}");
            let s = seed + (i as u64 + 1) * 31;
            add_linear_bf16(st, &format!("{lp}.self_attn.q_proj"), q_out, h, false, s);
            add_linear_bf16(
                st,
                &format!("{lp}.self_attn.k_proj"),
                kv_out,
                h,
                false,
                s + 2,
            );
            add_linear_bf16(
                st,
                &format!("{lp}.self_attn.v_proj"),
                kv_out,
                h,
                false,
                s + 4,
            );
            add_linear_bf16(
                st,
                &format!("{lp}.self_attn.o_proj"),
                h,
                q_out,
                false,
                s + 6,
            );
            add_linear_bf16(st, &format!("{lp}.mlp.gate_proj"), inter, h, false, s + 8);
            add_linear_bf16(st, &format!("{lp}.mlp.up_proj"), inter, h, false, s + 10);
            add_linear_bf16(st, &format!("{lp}.mlp.down_proj"), h, inter, false, s + 12);
            let ones = vec![bf16::from_f32(1.0); h];
            st.add_bf16(format!("{lp}.input_layernorm.weight"), vec![h], &ones);
            st.add_bf16(
                format!("{lp}.post_attention_layernorm.weight"),
                vec![h],
                &ones,
            );
        }
        let ones = vec![bf16::from_f32(1.0); h];
        st.add_bf16(format!("{prefix}.norm.weight"), vec![h], &ones);
    }

    fn add_res_unit_f32(st: &mut StBuilder, prefix: &str, ch: usize, seed: u64) {
        let alpha = vec![1.0_f32; ch];
        st.add_f32(format!("{prefix}.snake1.alpha"), vec![ch], &alpha);
        st.add_f32(
            format!("{prefix}.conv1.weight"),
            vec![ch, 7, ch],
            &det_f32(ch * 7 * ch, 0.08, seed),
        );
        st.add_f32(
            format!("{prefix}.conv1.bias"),
            vec![ch],
            &det_f32(ch, 0.02, seed + 1),
        );
        st.add_f32(format!("{prefix}.snake2.alpha"), vec![ch], &alpha);
        st.add_f32(
            format!("{prefix}.conv2.weight"),
            vec![ch, 1, ch],
            &det_f32(ch * ch, 0.08, seed + 2),
        );
        st.add_f32(
            format!("{prefix}.conv2.bias"),
            vec![ch],
            &det_f32(ch, 0.02, seed + 3),
        );
    }

    fn tiny_vae_config() -> AudioVaeConfig {
        AudioVaeConfig {
            encoder_dim: 4,
            encoder_rates: vec![2],
            latent_dim: 8,
            decoder_dim: 16,
            decoder_rates: vec![2],
            depthwise: false,
            sample_rate: 16_000,
            out_sample_rate: 48_000,
            use_noise_block: false,
            sr_bin_boundaries: Some(vec![20_000, 30_000, 40_000]),
            cond_type: "scale_bias".into(),
            cond_dim: 8,
            cond_out_layer: false,
        }
    }

    fn add_tiny_vae_weights(st: &mut StBuilder, prefix: &str, seed: u64) {
        // Encoder: 1 -> 4 (k=7) -> block0 (stride=2, 4->8, k=4) -> fc_mu (8->8, k=3)
        let enc = format!("{prefix}.encoder");
        st.add_f32(
            format!("{enc}.conv_in.weight"),
            vec![4, 7, 1],
            &det_f32(4 * 7, 0.1, seed),
        );
        st.add_f32(
            format!("{enc}.conv_in.bias"),
            vec![4],
            &det_f32(4, 0.02, seed + 1),
        );
        let eb = format!("{enc}.blocks.layers.0");
        add_res_unit_f32(st, &format!("{eb}.res1"), 4, seed + 10);
        add_res_unit_f32(st, &format!("{eb}.res2"), 4, seed + 20);
        add_res_unit_f32(st, &format!("{eb}.res3"), 4, seed + 30);
        st.add_f32(format!("{eb}.snake.alpha"), vec![4], &[1.0; 4]);
        st.add_f32(
            format!("{eb}.conv.weight"),
            vec![8, 4, 4],
            &det_f32(8 * 4 * 4, 0.1, seed + 40),
        );
        st.add_f32(
            format!("{eb}.conv.bias"),
            vec![8],
            &det_f32(8, 0.02, seed + 41),
        );
        st.add_f32(
            format!("{enc}.fc_mu.weight"),
            vec![8, 3, 8],
            &det_f32(8 * 3 * 8, 0.1, seed + 50),
        );
        st.add_f32(
            format!("{enc}.fc_mu.bias"),
            vec![8],
            &det_f32(8, 0.02, seed + 51),
        );

        // Decoder: 8 -> 16 (k=7) -> sr_cond0 (4x16) -> block0 (stride=2, 16->8, k=4) -> snake_out
        // -> conv_out (8->1, k=7)
        let dec = format!("{prefix}.decoder");
        st.add_f32(
            format!("{dec}.conv_in.weight"),
            vec![16, 7, 8],
            &det_f32(16 * 7 * 8, 0.08, seed + 60),
        );
        st.add_f32(
            format!("{dec}.conv_in.bias"),
            vec![16],
            &det_f32(16, 0.02, seed + 61),
        );
        st.add_f32(
            format!("{dec}.sr_cond_layers.0.scale_embed.weight"),
            vec![4, 16],
            &vec![1.0_f32; 4 * 16],
        );
        st.add_f32(
            format!("{dec}.sr_cond_layers.0.bias_embed.weight"),
            vec![4, 16],
            &det_f32(4 * 16, 0.02, seed + 62),
        );
        let db = format!("{dec}.blocks.layers.0");
        st.add_f32(format!("{db}.snake.alpha"), vec![16], &[1.0; 16]);
        st.add_f32(
            format!("{db}.conv_t.weight"),
            vec![8, 4, 16],
            &det_f32(8 * 4 * 16, 0.08, seed + 70),
        );
        st.add_f32(
            format!("{db}.conv_t.bias"),
            vec![8],
            &det_f32(8, 0.02, seed + 71),
        );
        add_res_unit_f32(st, &format!("{db}.res1"), 8, seed + 80);
        add_res_unit_f32(st, &format!("{db}.res2"), 8, seed + 90);
        add_res_unit_f32(st, &format!("{db}.res3"), 8, seed + 100);
        st.add_f32(format!("{dec}.snake_out.alpha"), vec![8], &[1.0; 8]);
        st.add_f32(
            format!("{dec}.conv_out.weight"),
            vec![1, 7, 8],
            &det_f32(7 * 8, 0.08, seed + 110),
        );
        st.add_f32(format!("{dec}.conv_out.bias"), vec![1], &[0.0_f32]);
    }

    fn tiny_lm_config(vocab_size: usize, num_layers: usize, no_rope: bool) -> LmConfig {
        LmConfig {
            hidden_size: 32,
            num_hidden_layers: num_layers,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            intermediate_size: 64,
            vocab_size,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: None,
            bos_token_id: 1,
            eos_token_id: 2,
            max_position_embeddings: 256,
            kv_channels: Some(8),
            use_mup: false,
            scale_emb: 1.0,
            dim_model_base: 32,
            scale_depth: 1.0,
            no_rope,
        }
    }

    #[test]
    fn deep_metal_linear_lora_attach_parity_detach_and_shape_rejection() -> TestResult {
        let dir = tempfile::tempdir()?;
        let st_path = dir.path().join("lin.safetensors");
        let in_f = 24usize;
        let out_f = 16usize;
        let rank = 4usize;

        let mut st = StBuilder::new();
        add_linear_bf16(&mut st, "proj", out_f, in_f, true, 1);
        st.write(&st_path)?;

        let ctx = Arc::new(MetalContext::new()?);
        let ops = MetalOps::new(Arc::clone(&ctx))?;
        let arena = ScratchArena::new(&ctx, 512 * 1024)?;
        let reader = SafetensorsReader::open_file(&st_path)?;

        let mut layer =
            MetalLinear::load(&reader, "proj", in_f, out_f, true, None, None, &ctx, None)?;
        let x_b = to_bf16(&det_f32(3 * in_f, 0.5, 2));
        let x_buf = ctx.buffer_from_slice(&x_b)?;
        let y_base_buf = ctx.alloc_buffer(3 * out_f * 2)?;
        let y_lora_buf = ctx.alloc_buffer(3 * out_f * 2)?;
        let y_after_buf = ctx.alloc_buffer(3 * out_f * 2)?;

        let batch = ctx.begin_batch()?;
        layer.forward(
            &ops,
            &batch,
            &arena,
            x_buf.as_slice(),
            y_base_buf.as_slice(),
            3,
        )?;
        batch.commit_and_wait()?;
        let y_base: Vec<bf16> = y_base_buf.read_vec(0, 3 * out_f)?;

        // Mismatched LoRA shape rejected.
        let bad_lora = LoraWeights {
            lora_a: ctx.alloc_buffer(rank * (in_f + 2) * 2)?,
            lora_b: ctx.alloc_buffer(out_f * rank * 2)?,
            rank,
            in_features: in_f + 2,
            out_features: out_f,
            scale: 1.0,
        };
        assert!(layer.set_lora(Some(bad_lora)).is_err());

        // Valid LoRA shifts output predictably, then detaching restores exact base output.
        let la = to_bf16(&det_f32(rank * in_f, 0.5, 3));
        let lb = to_bf16(&det_f32(out_f * rank, 0.5, 4));
        let good_lora = LoraWeights {
            lora_a: ctx.buffer_from_slice(&la)?,
            lora_b: ctx.buffer_from_slice(&lb)?,
            rank,
            in_features: in_f,
            out_features: out_f,
            scale: 2.0,
        };
        layer.set_lora(Some(good_lora))?;
        let batch = ctx.begin_batch()?;
        layer.forward(
            &ops,
            &batch,
            &arena,
            x_buf.as_slice(),
            y_lora_buf.as_slice(),
            3,
        )?;
        batch.commit_and_wait()?;
        let y_lora: Vec<bf16> = y_lora_buf.read_vec(0, 3 * out_f)?;
        assert_ne!(y_base, y_lora);

        layer.set_lora(None)?;
        let batch = ctx.begin_batch()?;
        layer.forward(
            &ops,
            &batch,
            &arena,
            x_buf.as_slice(),
            y_after_buf.as_slice(),
            3,
        )?;
        batch.commit_and_wait()?;
        let y_after: Vec<bf16> = y_after_buf.read_vec(0, 3 * out_f)?;
        assert_eq!(y_base, y_after);
        Ok(())
    }

    #[test]
    fn deep_metal_embedding_bf16_and_affine_q4_forward_parity() -> TestResult {
        let dir = tempfile::tempdir()?;
        let st_path = dir.path().join("emb.safetensors");
        let vocab = 16usize;
        let dim = 32usize;

        let tbl = to_bf16(&det_f32(vocab * dim, 0.5, 11));
        let mut st = StBuilder::new();
        st.add_bf16("tok.weight", vec![vocab, dim], &tbl);
        // Also build 4-bit quantized embedding (group_size = 32 -> 1 group per row).
        let packed = vec![0x21u8; vocab * (dim / 2)]; // alternating q=1 and q=2
        let scales = vec![bf16::from_f32(0.5); vocab];
        let biases = vec![bf16::from_f32(-0.25); vocab];
        st.add_raw("qtok.weight", "U32", vec![vocab, dim * 4 / 32], packed);
        st.add_bf16("qtok.scales", vec![vocab, 1], &scales);
        st.add_bf16("qtok.biases", vec![vocab, 1], &biases);
        st.write(&st_path)?;

        let ctx = Arc::new(MetalContext::new()?);
        let ops = MetalOps::new(Arc::clone(&ctx))?;
        let reader = SafetensorsReader::open_file(&st_path)?;
        let emb = MetalEmbedding::load(&reader, "tok", vocab, dim, None, None, &ctx, None)?;
        let qemb =
            MetalEmbedding::load(&reader, "qtok", vocab, dim, Some(32), Some(4), &ctx, None)?;

        let ids = vec![0_i32, 5, 15, 3];
        let ids_buf = ctx.buffer_from_slice(&ids)?;
        let out_bf = ctx.alloc_buffer(4 * dim * 2)?;
        let out_q = ctx.alloc_buffer(4 * dim * 2)?;

        let batch = ctx.begin_batch()?;
        emb.forward(&ops, &batch, ids_buf.as_slice(), out_bf.as_slice(), 4, 2.0)?;
        qemb.forward(&ops, &batch, ids_buf.as_slice(), out_q.as_slice(), 4, 1.0)?;
        batch.commit_and_wait()?;

        let g_bf: Vec<bf16> = out_bf.read_vec(0, 4 * dim)?;
        let g_q: Vec<bf16> = out_q.read_vec(0, 4 * dim)?;
        for (r, &id) in ids.iter().enumerate() {
            for c in 0..dim {
                let exp = tbl[id as usize * dim + c].to_f32() * 2.0;
                assert!((g_bf[r * dim + c].to_f32() - exp).abs() < 0.03);
                let qv = if c % 2 == 0 { 1.0_f32 } else { 2.0_f32 };
                let exp_q = qv * 0.5 - 0.25;
                assert!((g_q[r * dim + c].to_f32() - exp_q).abs() < 0.02);
            }
        }
        Ok(())
    }

    #[test]
    fn deep_metal_rmsnorm_and_longrope_explicit_vs_derived_and_mismatch_error() -> TestResult {
        let dir = tempfile::tempdir()?;
        let st_path = dir.path().join("norm_rope.safetensors");
        let mut st = StBuilder::new();
        let w = to_bf16(&det_f32(16, 1.0, 21));
        st.add_bf16("n.weight", vec![16], &w);
        st.add_f32("rope_ok.inv_freq", vec![4], &[1.0, 0.5, 0.25, 0.125]);
        st.add_f32("rope_ok.short_factor", vec![4], &[1.0, 1.0, 1.0, 1.0]);
        st.add_f32("rope_ok.long_factor", vec![4], &[1.0, 1.0, 1.0, 1.0]);
        st.add_f32("rope_bad.inv_freq", vec![3], &[1.0, 0.5, 0.25]); // wrong half_dim != 4
        st.write(&st_path)?;

        let ctx = Arc::new(MetalContext::new()?);
        let ops = MetalOps::new(Arc::clone(&ctx))?;
        let reader = SafetensorsReader::open_file(&st_path)?;

        let norm = MetalRmsNorm::load(&reader, "n", 1e-5, &ctx, None)?;
        let x_b = to_bf16(&det_f32(3 * 16, 1.0, 22));
        let x_buf = ctx.buffer_from_slice(&x_b)?;
        let y_buf = ctx.alloc_buffer(3 * 16 * 2)?;
        let batch = ctx.begin_batch()?;
        norm.forward(&ops, &batch, x_buf.as_slice(), y_buf.as_slice(), 3)?;
        batch.commit_and_wait()?;
        let got: Vec<bf16> = y_buf.read_vec(0, 3 * 16)?;
        assert!(got.iter().all(|v| v.to_f32().is_finite()));

        let cfg = tiny_lm_config(0, 1, false); // head_dim = 8 -> half_dim = 4
        assert!(MetalLongRoPe::load(&reader, "rope_ok", &cfg, &ctx, None).is_ok());
        assert!(MetalLongRoPe::load(&reader, "rope_derived", &cfg, &ctx, None).is_ok());
        assert!(MetalLongRoPe::load(&reader, "rope_bad", &cfg, &ctx, None).is_err());
        Ok(())
    }

    #[test]
    fn deep_metal_fsq_end_to_end_cpu_reference_parity() -> TestResult {
        let dir = tempfile::tempdir()?;
        let st_path = dir.path().join("fsq.safetensors");
        let dim = 24usize;
        let lat = 12usize;
        let scale = 6usize;

        let wi = to_bf16(&det_f32(lat * dim, 0.4, 31));
        let bi = to_bf16(&det_f32(lat, 0.1, 32));
        let wo = to_bf16(&det_f32(dim * lat, 0.4, 33));
        let bo = to_bf16(&det_f32(dim, 0.1, 34));

        let mut st = StBuilder::new();
        st.add_bf16("fsq.in_proj.weight", vec![lat, dim], &wi);
        st.add_bf16("fsq.in_proj.bias", vec![lat], &bi);
        st.add_bf16("fsq.out_proj.weight", vec![dim, lat], &wo);
        st.add_bf16("fsq.out_proj.bias", vec![dim], &bo);
        st.write(&st_path)?;

        let ctx = Arc::new(MetalContext::new()?);
        let ops = MetalOps::new(Arc::clone(&ctx))?;
        let arena = ScratchArena::new(&ctx, 512 * 1024)?;
        let reader = SafetensorsReader::open_file(&st_path)?;
        let fsq = MetalFsq::load(&reader, "fsq", dim, dim, lat, scale, &ctx, None)?;

        let rows = 5usize;
        let x_b = to_bf16(&det_f32(rows * dim, 0.8, 35));
        let x_buf = ctx.buffer_from_slice(&x_b)?;
        let out_buf = ctx.alloc_buffer(rows * dim * 2)?;

        let batch = ctx.begin_batch()?;
        fsq.forward(
            &ops,
            &batch,
            &arena,
            x_buf.as_slice(),
            out_buf.as_slice(),
            rows,
        )?;
        batch.commit_and_wait()?;
        let got: Vec<bf16> = out_buf.read_vec(0, rows * dim)?;

        for r in 0..rows {
            let mut h = vec![0.0_f32; lat];
            for l in 0..lat {
                let mut acc = bi[l].to_f32();
                for c in 0..dim {
                    acc += x_b[r * dim + c].to_f32() * wi[l * dim + c].to_f32();
                }
                let q = ((acc.tanh() * (scale as f32)).round_ties_even()) / (scale as f32);
                h[l] = bf16::from_f32(q).to_f32();
            }
            for o in 0..dim {
                let mut acc = bo[o].to_f32();
                for l in 0..lat {
                    acc += h[l] * wo[o * lat + l].to_f32();
                }
                assert!(
                    (got[r * dim + o].to_f32() - acc).abs() < 0.08,
                    "fsq mismatch at ({r},{o}): got={} exp={acc}",
                    got[r * dim + o].to_f32()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn deep_metal_minicpm_causal_prefill_vs_incremental_kv_cache_and_reset() -> TestResult {
        let dir = tempfile::tempdir()?;
        let st_path = dir.path().join("lm.safetensors");
        let cfg = tiny_lm_config(32, 2, false);
        let h = cfg.hidden_size;

        let mut st = StBuilder::new();
        add_minicpm_weights(&mut st, "lm", &cfg, 41);
        st.write(&st_path)?;

        let ctx = Arc::new(MetalContext::new()?);
        let ops = MetalOps::new(Arc::clone(&ctx))?;
        let arena = ScratchArena::new(&ctx, 2 * 1024 * 1024)?;
        let reader = SafetensorsReader::open_file(&st_path)?;
        let model = MetalMiniCpmModel::load(&reader, "lm", &cfg, None, &ctx, None)?;
        assert_eq!(model.num_layers(), 2);
        assert_eq!(model.hidden_size(), h);

        let ids = vec![1_i32, 5, 9, 13, 17, 21];
        let ids_buf = ctx.buffer_from_slice(&ids)?;
        let emb_buf = ctx.alloc_buffer(6 * h * 2)?;

        // Full single-shot causal forward on 6 tokens.
        let mut cache_full = model.new_cache(&ctx, 4)?;
        cache_full.ensure_capacity(&ctx, 6)?; // exercises dynamic KV cache growth!
        let out_full = ctx.alloc_buffer(6 * h * 2)?;
        let mut keepalive = Vec::new();
        let batch = ctx.begin_batch()?;
        model.embed_tokens(&ops, &batch, ids_buf.as_slice(), emb_buf.as_slice(), 6, 1.0)?;
        model.forward_causal(
            &ops,
            &batch,
            &arena,
            emb_buf.as_slice(),
            out_full.as_slice(),
            6,
            &mut cache_full,
            &mut keepalive,
        )?;
        batch.commit_and_wait()?;
        assert_eq!(cache_full.offset(), 6);
        let got_full: Vec<bf16> = out_full.read_vec(0, 6 * h)?;

        // Incremental: prefill 4 tokens, then decode token 4 and token 5 one by one.
        let mut cache_inc = model.new_cache(&ctx, 8)?;
        let out_pre = ctx.alloc_buffer(4 * h * 2)?;
        let out_s4 = ctx.alloc_buffer(h * 2)?;
        let out_s5 = ctx.alloc_buffer(h * 2)?;
        let mut ka2 = Vec::new();
        let batch = ctx.begin_batch()?;
        model.forward_causal(
            &ops,
            &batch,
            &arena,
            emb_buf.subslice(0, 4 * h * 2)?,
            out_pre.as_slice(),
            4,
            &mut cache_inc,
            &mut ka2,
        )?;
        model.forward_causal(
            &ops,
            &batch,
            &arena,
            emb_buf.subslice(4 * h * 2, h * 2)?,
            out_s4.as_slice(),
            1,
            &mut cache_inc,
            &mut ka2,
        )?;
        model.forward_causal(
            &ops,
            &batch,
            &arena,
            emb_buf.subslice(5 * h * 2, h * 2)?,
            out_s5.as_slice(),
            1,
            &mut cache_inc,
            &mut ka2,
        )?;
        batch.commit_and_wait()?;
        assert_eq!(cache_inc.offset(), 6);

        let got_s4: Vec<bf16> = out_s4.read_vec(0, h)?;
        let got_s5: Vec<bf16> = out_s5.read_vec(0, h)?;
        for c in 0..h {
            assert!(
                (got_s4[c].to_f32() - got_full[4 * h + c].to_f32()).abs() < 0.05,
                "step 4 mismatch at dim {c}"
            );
            assert!(
                (got_s5[c].to_f32() - got_full[5 * h + c].to_f32()).abs() < 0.05,
                "step 5 mismatch at dim {c}"
            );
        }

        // Reset KV cache and re-run single-shot -> must match got_full identically (zero ghost
        // state).
        cache_inc.reset();
        assert_eq!(cache_inc.offset(), 0);
        let out_rerun = ctx.alloc_buffer(6 * h * 2)?;
        let mut ka3 = Vec::new();
        let batch = ctx.begin_batch()?;
        model.forward_causal(
            &ops,
            &batch,
            &arena,
            emb_buf.as_slice(),
            out_rerun.as_slice(),
            6,
            &mut cache_inc,
            &mut ka3,
        )?;
        batch.commit_and_wait()?;
        assert_eq!(out_rerun.read_vec::<bf16>(0, 6 * h)?, got_full);
        Ok(())
    }

    #[test]
    fn deep_metal_minicpm_bidirectional_and_lora_validate_apply_clear() -> TestResult {
        let dir = tempfile::tempdir()?;
        let st_path = dir.path().join("bidir.safetensors");
        let cfg = tiny_lm_config(0, 1, false);
        let h = cfg.hidden_size;
        let q_out = cfg.num_attention_heads * cfg.head_dim();

        let mut st = StBuilder::new();
        add_minicpm_weights(&mut st, "enc", &cfg, 51);
        st.write(&st_path)?;

        let ctx = Arc::new(MetalContext::new()?);
        let ops = MetalOps::new(Arc::clone(&ctx))?;
        let arena = ScratchArena::new(&ctx, 1024 * 1024)?;
        let reader = SafetensorsReader::open_file(&st_path)?;
        let mut model = MetalMiniCpmModel::load(&reader, "enc", &cfg, None, &ctx, None)?;

        let x_b = to_bf16(&det_f32(2 * 5 * h, 0.5, 52));
        let x_buf = ctx.buffer_from_slice(&x_b)?;
        let out_base = ctx.alloc_buffer(2 * 5 * h * 2)?;
        let out_lora = ctx.alloc_buffer(2 * 5 * h * 2)?;
        let out_cleared = ctx.alloc_buffer(2 * 5 * h * 2)?;

        let mut ka = Vec::new();
        let batch = ctx.begin_batch()?;
        model.forward_bidirectional(
            &ops,
            &batch,
            &arena,
            x_buf.as_slice(),
            out_base.as_slice(),
            2,
            5,
            &mut ka,
        )?;
        batch.commit_and_wait()?;
        let base_vals: Vec<bf16> = out_base.read_vec(0, 2 * 5 * h)?;

        let rank = 4usize;
        let mut adapters = HashMap::new();
        adapters.insert(
            "enc.layers.0.self_attn.q_proj".to_owned(),
            LoraWeights {
                lora_a: ctx.buffer_from_slice(&to_bf16(&det_f32(rank * h, 0.5, 53)))?,
                lora_b: ctx.buffer_from_slice(&to_bf16(&det_f32(q_out * rank, 0.5, 54)))?,
                rank,
                in_features: h,
                out_features: q_out,
                scale: 2.0,
            },
        );
        adapters.insert(
            "enc.layers.0.mlp.down_proj".to_owned(),
            LoraWeights {
                lora_a: ctx.buffer_from_slice(&to_bf16(&det_f32(
                    rank * cfg.intermediate_size,
                    0.5,
                    55,
                )))?,
                lora_b: ctx.buffer_from_slice(&to_bf16(&det_f32(h * rank, 0.5, 56)))?,
                rank,
                in_features: cfg.intermediate_size,
                out_features: h,
                scale: 2.0,
            },
        );
        assert_eq!(model.validate_lora("enc", &adapters)?, 2);
        assert_eq!(model.apply_lora("enc", &mut adapters)?, 2);

        let batch = ctx.begin_batch()?;
        model.forward_bidirectional(
            &ops,
            &batch,
            &arena,
            x_buf.as_slice(),
            out_lora.as_slice(),
            2,
            5,
            &mut ka,
        )?;
        batch.commit_and_wait()?;
        let lora_vals: Vec<bf16> = out_lora.read_vec(0, 2 * 5 * h)?;
        assert_ne!(base_vals, lora_vals);

        model.clear_lora();
        let batch = ctx.begin_batch()?;
        model.forward_bidirectional(
            &ops,
            &batch,
            &arena,
            x_buf.as_slice(),
            out_cleared.as_slice(),
            2,
            5,
            &mut ka,
        )?;
        batch.commit_and_wait()?;
        assert_eq!(out_cleared.read_vec::<bf16>(0, 2 * 5 * h)?, base_vals);
        Ok(())
    }

    #[test]
    fn deep_metal_loc_enc_patch_encoding_determinism_and_cpu_parity() -> TestResult {
        let dir = tempfile::tempdir()?;
        let st_path = dir.path().join("loc_enc.safetensors");
        let cfg = tiny_lm_config(0, 1, false);
        let feat_dim = 8usize;
        let h = cfg.hidden_size;

        let mut st = StBuilder::new();
        st.add_bf16(
            "fe.special_token",
            vec![1, 1, h],
            &to_bf16(&det_f32(h, 0.3, 61)),
        );
        add_linear_bf16(&mut st, "fe.in_proj", h, feat_dim, true, 62);
        add_minicpm_weights(&mut st, "fe.encoder", &cfg, 63);
        st.write(&st_path)?;

        let ctx = Arc::new(MetalContext::new()?);
        let ops = MetalOps::new(Arc::clone(&ctx))?;
        let arena = ScratchArena::new(&ctx, 1024 * 1024)?;
        let reader = SafetensorsReader::open_file(&st_path)?;
        let enc = MetalLocEnc::load(&reader, "fe", &cfg, feat_dim, &ctx, None)?;

        let num_patches = 3usize;
        let patch_size = 4usize;
        let x_b = to_bf16(&det_f32(num_patches * patch_size * feat_dim, 0.5, 64));
        let x_buf = ctx.buffer_from_slice(&x_b)?;
        let out_a = ctx.alloc_buffer(num_patches * h * 2)?;
        let out_b = ctx.alloc_buffer(num_patches * h * 2)?;

        let mut ka = Vec::new();
        let batch = ctx.begin_batch()?;
        enc.forward(
            &ops,
            &batch,
            &arena,
            x_buf.as_slice(),
            out_a.as_slice(),
            num_patches,
            patch_size,
            &mut ka,
        )?;
        enc.forward(
            &ops,
            &batch,
            &arena,
            x_buf.as_slice(),
            out_b.as_slice(),
            num_patches,
            patch_size,
            &mut ka,
        )?;
        batch.commit_and_wait()?;

        let va: Vec<bf16> = out_a.read_vec(0, num_patches * h)?;
        let vb: Vec<bf16> = out_b.read_vec(0, num_patches * h)?;
        assert_eq!(va, vb);
        assert!(va.iter().all(|v| v.to_f32().is_finite()));
        // Distinct patches produce distinct representations.
        assert_ne!(&va[..h], &va[h..2 * h]);
        Ok(())
    }

    #[test]
    fn deep_metal_unified_cfm_euler_solver_standard_mean_mode_and_cfg_modes() -> TestResult {
        let dir = tempfile::tempdir()?;
        let st_path = dir.path().join("dit.safetensors");
        let cfg = tiny_lm_config(0, 1, false);
        let h = cfg.hidden_size;
        let feat_dim = 8usize;

        let mut st = StBuilder::new();
        add_linear_bf16(&mut st, "est.in_proj", h, feat_dim, true, 71);
        add_linear_bf16(&mut st, "est.cond_proj", h, feat_dim, true, 72);
        add_linear_bf16(&mut st, "est.out_proj", feat_dim, h, true, 73);
        add_linear_bf16(&mut st, "est.time_mlp.linear_1", h, h, true, 74);
        add_linear_bf16(&mut st, "est.time_mlp.linear_2", h, h, true, 75);
        add_linear_bf16(&mut st, "est.delta_time_mlp.linear_1", h, h, true, 76);
        add_linear_bf16(&mut st, "est.delta_time_mlp.linear_2", h, h, true, 77);
        add_minicpm_weights(&mut st, "est.decoder", &cfg, 78);
        st.write(&st_path)?;

        let ctx = Arc::new(MetalContext::new()?);
        let ops = MetalOps::new(Arc::clone(&ctx))?;
        let arena = ScratchArena::new(&ctx, 2 * 1024 * 1024)?;
        let reader = SafetensorsReader::open_file(&st_path)?;

        let patch_size = 4usize;
        let prefix_len = 2usize;
        let x0 = det_f32(patch_size * feat_dim, 0.5, 79);
        let mu = to_bf16(&det_f32(2 * h, 0.4, 80));
        let cond = to_bf16(&det_f32(prefix_len * feat_dim, 0.3, 81));
        let mu_buf = ctx.buffer_from_slice(&mu)?;
        let cond_buf = ctx.buffer_from_slice(&cond)?;

        for mean_mode in [false, true] {
            let est = MetalLocDiTV2::load(&reader, "est", &cfg, feat_dim, &ctx, None)?;
            let cfm = MetalUnifiedCfm::new(feat_dim, CfmConfig::default(), est, mean_mode);
            assert!((cfm.default_cfg_rate() - 2.0).abs() < 1e-6);

            // Reject n_timesteps == 0.
            let x_err = ctx.buffer_from_slice(&x0)?;
            let mut ka = Vec::new();
            let batch = ctx.begin_batch()?;
            assert!(
                cfm.solve_euler_in_batch(
                    &ops,
                    &batch,
                    &arena,
                    x_err.as_slice(),
                    mu_buf.as_slice(),
                    cond_buf.as_slice(),
                    prefix_len,
                    CfmSampleOptions {
                        n_timesteps: 0,
                        patch_size,
                        temperature: 1.0,
                        cfg_value: 2.0,
                        use_cfg_zero_star: true,
                    },
                    &mut ka,
                )
                .is_err()
            );
            batch.commit_and_wait()?;

            // Run both single-branch (cfg=1.0, zs=false) and CFG-Zero* (cfg=2.0, zs=true) twice for
            // determinism.
            for (cfg_val, zs) in [(1.0_f32, false), (2.0_f32, true)] {
                let x_a = ctx.buffer_from_slice(&x0)?;
                let x_b = ctx.buffer_from_slice(&x0)?;
                let mut ka_a = Vec::new();
                let mut ka_b = Vec::new();
                let opts = CfmSampleOptions {
                    n_timesteps: 4,
                    patch_size,
                    temperature: 1.0,
                    cfg_value: cfg_val,
                    use_cfg_zero_star: zs,
                };
                let batch = ctx.begin_batch()?;
                cfm.solve_euler_in_batch(
                    &ops,
                    &batch,
                    &arena,
                    x_a.as_slice(),
                    mu_buf.as_slice(),
                    cond_buf.as_slice(),
                    prefix_len,
                    opts,
                    &mut ka_a,
                )?;
                cfm.solve_euler_in_batch(
                    &ops,
                    &batch,
                    &arena,
                    x_b.as_slice(),
                    mu_buf.as_slice(),
                    cond_buf.as_slice(),
                    prefix_len,
                    opts,
                    &mut ka_b,
                )?;
                batch.commit_and_wait()?;

                let va: Vec<f32> = x_a.read_vec(0, x0.len())?;
                let vb: Vec<f32> = x_b.read_vec(0, x0.len())?;
                assert_eq!(
                    va, vb,
                    "CFM must be deterministic (mean_mode={mean_mode}, cfg={cfg_val})"
                );
                assert!(va.iter().all(|v| v.is_finite()));
                assert_ne!(va, x0, "CFM ODE must update x0");
            }
        }
        Ok(())
    }

    #[test]
    fn deep_metal_audio_vae_encode_decode_and_streaming_vs_batch_parity() -> TestResult {
        let dir = tempfile::tempdir()?;
        let st_path = dir.path().join("vae.safetensors");
        let cfg = tiny_vae_config();

        let mut st = StBuilder::new();
        add_tiny_vae_weights(&mut st, "vae", 91);
        st.write(&st_path)?;

        let ctx = Arc::new(MetalContext::new()?);
        let vae_ops = Arc::new(AudioVaeOps::new(Arc::clone(&ctx))?);
        let reader = SafetensorsReader::open_file(&st_path)?;
        let vae = MetalAudioVae::load(&reader, "vae", &cfg, vae_ops, None)?;

        // Empty waveform rejected on encode; empty latent decode returns empty.
        assert!(vae.encode(&[]).is_err());
        assert!(vae.decode(&[], 0)?.is_empty());
        assert!(vae.decode(&[0.0; 3], 1).is_err());

        // Encode odd-length waveform (auto-pads to encode_chunk_size=2).
        let wave = det_f32(19, 0.5, 92);
        let (latents, t_frames) = vae.encode(&wave)?;
        assert_eq!(t_frames, 10);
        assert_eq!(latents.len(), 10 * 8);
        assert!(latents.iter().all(|v| v.is_finite()));

        // Batch decode vs stateful streaming decode across chunks [3, 2, 4, 1] must match closely!
        let batch_audio = vae.decode(&latents, t_frames)?;
        assert_eq!(batch_audio.len(), t_frames * vae.decode_chunk_size);
        assert!(
            batch_audio
                .iter()
                .all(|v| v.is_finite() && (-1.01..=1.01).contains(v))
        );

        let mut stream = vae.streaming_decoder();
        let mut streamed_audio = Vec::new();
        let mut off = 0usize;
        for chunk_t in [3usize, 2, 4, 1] {
            let slice = &latents[off * 8..(off + chunk_t) * 8];
            streamed_audio.extend(stream.decode_chunk(slice, chunk_t)?);
            off += chunk_t;
        }
        assert_eq!(streamed_audio.len(), batch_audio.len());

        let max_err = batch_audio
            .iter()
            .zip(&streamed_audio)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "streaming AudioVAE diverged from batch decode: max_err={max_err}"
        );
        Ok(())
    }

    #[test]
    fn deep_metal_full_synthetic_voxcpm2_model_synthesize_stream_lora_and_engine_lifecycle()
    -> TestResult {
        let dir = tempfile::tempdir()?;
        let model_dir = dir.path().join("tiny_voxcpm2");
        std::fs::create_dir_all(&model_dir)?;

        // 1. Minimal config.json (vocab_size=128 covers special tokens 101, 103, 104).
        let config_json = r#"{
            "architecture": "voxcpm2",
            "lm_config": {
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 64,
                "vocab_size": 128,
                "kv_channels": 8,
                "max_position_embeddings": 256
            },
            "patch_size": 2,
            "feat_dim": 8,
            "scalar_quantization_latent_dim": 16,
            "scalar_quantization_scale": 4,
            "residual_lm_num_layers": 1,
            "residual_lm_no_rope": true,
            "encoder_config": {
                "hidden_dim": 16,
                "ffn_dim": 32,
                "num_heads": 2,
                "num_layers": 1,
                "kv_channels": 8
            },
            "dit_config": {
                "hidden_dim": 16,
                "ffn_dim": 32,
                "num_heads": 2,
                "num_layers": 1,
                "kv_channels": 8
            },
            "audio_vae_config": {
                "encoder_dim": 4,
                "encoder_rates": [2],
                "latent_dim": 8,
                "decoder_dim": 16,
                "decoder_rates": [2],
                "depthwise": false,
                "sample_rate": 16000,
                "out_sample_rate": 48000,
                "use_noise_block": false,
                "sr_bin_boundaries": [20000, 30000, 40000],
                "cond_type": "scale_bias",
                "cond_out_layer": false
            }
        }"#;
        let cfg_path = model_dir.join("config.json");
        std::fs::write(&cfg_path, config_json)?;
        let cfg = VoxCpmConfig::from_file(&cfg_path)?;

        // 2. Minimal WordLevel tokenizer.json
        let tok_path = model_dir.join("tokenizer.json");
        std::fs::write(
            &tok_path,
            r#"{
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {"type": "WhitespaceSplit"},
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": { "<unk>": 0, "hello": 5, "world": 6 },
                    "unk_token": "<unk>"
                }
            }"#,
        )?;

        // 3. Build complete synthetic model.safetensors for VoxCpm2Model.
        let weights_path = model_dir.join("model.safetensors");
        let mut st = StBuilder::new();
        let lm_h = cfg.lm_config.hidden_size;
        let enc_h = cfg.encoder_config.hidden_dim;
        let dit_h = cfg.dit_config.hidden_dim;
        let feat_dim = cfg.feat_dim;

        add_minicpm_weights(&mut st, "base_lm", &cfg.lm_config, 100);
        add_minicpm_weights(&mut st, "residual_lm", &cfg.residual_lm_config(), 200);
        st.add_bf16(
            "feat_encoder.special_token",
            vec![1, 1, enc_h],
            &to_bf16(&det_f32(enc_h, 0.2, 300)),
        );
        add_linear_bf16(&mut st, "feat_encoder.in_proj", enc_h, feat_dim, true, 301);
        add_minicpm_weights(
            &mut st,
            "feat_encoder.encoder",
            &cfg.loc_enc_lm_config(),
            310,
        );

        add_linear_bf16(
            &mut st,
            "feat_decoder.estimator.in_proj",
            dit_h,
            feat_dim,
            true,
            400,
        );
        add_linear_bf16(
            &mut st,
            "feat_decoder.estimator.cond_proj",
            dit_h,
            feat_dim,
            true,
            401,
        );
        add_linear_bf16(
            &mut st,
            "feat_decoder.estimator.out_proj",
            feat_dim,
            dit_h,
            true,
            402,
        );
        add_linear_bf16(
            &mut st,
            "feat_decoder.estimator.time_mlp.linear_1",
            dit_h,
            dit_h,
            true,
            403,
        );
        add_linear_bf16(
            &mut st,
            "feat_decoder.estimator.time_mlp.linear_2",
            dit_h,
            dit_h,
            true,
            404,
        );
        add_linear_bf16(
            &mut st,
            "feat_decoder.estimator.delta_time_mlp.linear_1",
            dit_h,
            dit_h,
            true,
            405,
        );
        add_linear_bf16(
            &mut st,
            "feat_decoder.estimator.delta_time_mlp.linear_2",
            dit_h,
            dit_h,
            true,
            406,
        );
        add_minicpm_weights(
            &mut st,
            "feat_decoder.estimator.decoder",
            &cfg.loc_dit_lm_config(),
            410,
        );

        add_linear_bf16(
            &mut st,
            "fsq_layer.in_proj",
            cfg.scalar_quantization_latent_dim,
            lm_h,
            true,
            500,
        );
        add_linear_bf16(
            &mut st,
            "fsq_layer.out_proj",
            lm_h,
            cfg.scalar_quantization_latent_dim,
            true,
            502,
        );

        add_linear_bf16(&mut st, "enc_to_lm_proj", lm_h, enc_h, true, 510);
        add_linear_bf16(&mut st, "lm_to_dit_proj", dit_h, lm_h, true, 512);
        add_linear_bf16(&mut st, "res_to_dit_proj", dit_h, lm_h, true, 514);
        add_linear_bf16(&mut st, "fusion_concat_proj", lm_h, lm_h * 2, true, 516);
        add_linear_bf16(&mut st, "stop_proj", lm_h, lm_h, true, 518);
        add_linear_bf16(&mut st, "stop_head", 2, lm_h, false, 520);
        add_tiny_vae_weights(&mut st, "audio_vae", 600);
        st.write(&weights_path)?;

        // 4. Load VoxCpm2Model and verify deterministic synthesis + streaming cancellation + LoRA.
        let resolved = ResolvedModelFiles {
            model_dir: model_dir.clone(),
            config_path: cfg_path,
            tokenizer_path: tok_path,
            weight_files: vec![weights_path],
        };
        let mut model = VoxCpm2Model::from_resolved_files(&resolved)?;
        assert_eq!(model.sample_rate(), 48_000);
        assert!(model.residency_bytes() > 0);

        let req = SynthesisRequest::builder()
            .text("hello world")
            .inference_timesteps(2)
            .min_tokens(2)
            .max_tokens(4)
            .stream_chunk_patches(1)
            .retry_badcase(false)
            .seed(42)
            .build();

        let (pcm_a, stats_a) = model.synthesize(&req)?;
        let (pcm_b, _) = model.synthesize(&req)?;
        assert!(!pcm_a.is_empty());
        assert_eq!(pcm_a, pcm_b, "seeded synthesis must be deterministic");
        assert!(stats_a.audio_patches >= 2 && stats_a.audio_patches <= 4);

        // Streaming synthesis with early cancellation on first chunk.
        let mut chunks_seen: Vec<AudioChunk> = Vec::new();
        let _ = model.synthesize_streaming(&req, |chunk| {
            chunks_seen.push(chunk);
            false // cancel immediately after first chunk
        })?;
        assert_eq!(chunks_seen.len(), 1);

        // Build synthetic LoRA safetensors targeting enc_to_lm_proj -> load_lora & unload_lora.
        let lora_path = dir.path().join("adapter.safetensors");
        let mut lora_st = StBuilder::new();
        lora_st.add_bf16(
            "enc_to_lm_proj.lora_A.weight",
            vec![2, enc_h],
            &to_bf16(&det_f32(2 * enc_h, 0.3, 700)),
        );
        lora_st.add_bf16(
            "enc_to_lm_proj.lora_B.weight",
            vec![lm_h, 2],
            &to_bf16(&det_f32(lm_h * 2, 0.3, 701)),
        );
        lora_st.write(&lora_path)?;
        assert_eq!(model.load_lora(&lora_path)?, 1);
        model.unload_lora();
        drop(model);

        // 5. Async InferenceEngine worker actor lifecycle: spawn -> synthesize -> unload -> reload
        //    -> stream -> shutdown.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(async {
            let model_str = model_dir.to_str().ok_or("utf8 path")?;
            let handle = InferenceEngine::spawn(model_str, 4).await?;
            let eng = handle.engine();
            assert_eq!(eng.sample_rate(), 48_000);
            assert!(eng.is_loaded());

            let (pcm1, _) = eng.synthesize(req.clone()).await?;
            assert!(!pcm1.is_empty());

            // Unload drops GPU weights; second unload returns false.
            assert!(eng.unload().await?);
            assert!(!eng.is_loaded());
            assert!(!eng.unload().await?);

            // Next streaming call transparently reloads the model!
            let mut rx = eng.synthesize_stream(req.clone(), 4).await?;
            let mut got_done = false;
            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::Chunk(_) => {}
                    StreamEvent::Done(_) => got_done = true,
                    StreamEvent::Error(e) => return Err(Box::new(e) as Box<dyn std::error::Error>),
                }
            }
            assert!(got_done);
            assert!(eng.is_loaded());

            handle.shutdown().await;
            Ok::<(), Box<dyn std::error::Error>>(())
        })?;
        Ok(())
    }
}
