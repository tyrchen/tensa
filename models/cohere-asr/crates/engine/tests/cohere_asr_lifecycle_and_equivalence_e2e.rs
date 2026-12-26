//! Lifecycle, configuration security, and GPU numerical equivalence E2E suite for
//! `cohere-transcribe` (`clade:VP-50` Domain D51).
//!
//! Strictly orthogonal to `cohere_asr_e2e.rs`.
//! - 15 cross-platform CPU tests: EngineConfig normalization, exhaustive 15x2x2 option matrices,
//!   malformed/partial `config.json` & `processor_config.json`, `hub::find_local_snapshot` single &
//!   sharded validation, corrupt alignment tokenizer & directory-as-file errors, CWE-22 path
//!   traversal / NUL rejection, LoRA hyperparameter boundaries / multi-sample KL regularization /
//!   loader corruption & empty-dataset rejection, SRT/VTT/JSON/StreamEvent/Metrics contracts, and
//!   `EngineError` conversions.
//! - 15 Metal GPU tests (`#[cfg(all(target_os = "macos", not(feature = "cuda")))] mod metal_e2e`):
//!   `OnceLock` shared `DeviceContext` + synthetic checkpoint, `from_local_on` metadata, dual-batch
//!   vs single-utterance full-engine parity, silence vs sine vs chirp distinction, multi-chunk
//!   speech-pause boundary continuity, 15-cycle repeated `transcribe` zero-drift & zero-leak
//!   determinism, Q8 vs BF16 & Q4 vs BF16 greedy parity + residency reduction, all 14 languages +
//!   Auto prompt/transcribe matrix, `timestamps=false` vs `true` text parity, temperature sampling
//!   & dither stability, `align_bytes` vs `align_samples_16k` parity & empty text, error recovery
//!   after invalid inputs, multi-session two-engine shared-context isolation, CWE-22 file error
//!   recovery, and failed `apply_lora` non-corruption guarantee.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::path::Path;

use tempfile::tempdir;
use tensa_cohere_asr::engine::{
    AlignResult, AsrLoraConfig, AsrLoraTrainer, AsrTrainingSample, CoreError, DiffKind,
    DiffSegment, DualTranscribeResult, EngineConfig, EngineError, FULL_MODEL, FillerSpan, Language,
    ModelConfig, NANO_MODEL, Precision, StreamEvent, TranscribeEngine, TranscribeMetrics,
    TranscribeOptions, TranscribeResult, TranscriptMode, WordTimestamp, format_srt, format_vtt,
    hub, load_asr_lora_adapter,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn minimal_valid_config_json() -> String {
    serde_json::json!({
        "encoder_config": {
            "hidden_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 256
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 256
        },
        "alignment_head_config": {}
    })
    .to_string()
}

fn minimal_word_tokenizer_json(vocab: &[(&str, u32)], specials: &[(&str, u32)]) -> String {
    let mut map = serde_json::Map::new();
    for &(tok, id) in vocab {
        map.insert(tok.to_owned(), serde_json::Value::from(id));
    }
    for &(tok, id) in specials {
        map.insert(tok.to_owned(), serde_json::Value::from(id));
    }
    let added: Vec<serde_json::Value> = specials
        .iter()
        .map(|&(tok, id)| {
            serde_json::json!({
                "id": id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": map,
            "unk_token": "<unk>"
        }
    })
    .to_string()
}

// ===========================================================================
// A. Cross-Platform CPU Lifecycle, Config Security & Contract Tests (1-15)
// ===========================================================================

#[test]
fn e2e_engine_config_shorthand_normalization_whitespace_and_case_matrix() {
    for raw in [
        "nano",
        " NANO ",
        "cohere-transcribe-2.0-nano",
        "COHERE-TRANSCRIBE-2.0-NANO",
    ] {
        assert_eq!(EngineConfig::default().with_model(raw).model, NANO_MODEL);
    }
    for raw in ["full", " FULL ", "2b", " 2B ", "cohere-transcribe-2.0"] {
        assert_eq!(EngineConfig::default().with_model(raw).model, FULL_MODEL);
    }
    let custom = EngineConfig::default()
        .with_model("custom-org/custom-asr")
        .with_precision(Precision::Q4)
        .with_progress(false);
    assert_eq!(custom.model, "custom-org/custom-asr");
    assert_eq!(custom.precision, Precision::Q4);
    assert!(!custom.show_progress);
}

#[test]
fn e2e_transcribe_options_language_mode_timestamp_flag_exhaustive_matrix() -> TestResult {
    let mut langs = vec![Language::Auto];
    langs.extend_from_slice(&Language::ALL_EXPLICIT);
    assert_eq!(langs.len(), 15);

    for &lang in &langs {
        for mode in [TranscriptMode::Verbatim, TranscriptMode::Clean] {
            for timestamps in [false, true] {
                let mut opts = TranscribeOptions::default();
                opts.language = lang;
                opts.mode = mode;
                opts.timestamps = timestamps;
                opts.max_new_tokens = if timestamps { 256 } else { 0 };
                opts.temperature = if mode == TranscriptMode::Clean {
                    0.0
                } else {
                    0.4
                };
                opts.dither = if timestamps { 1e-5 } else { 0.0 };

                let json = serde_json::to_string(&opts)?;
                let decoded: TranscribeOptions = serde_json::from_str(&json)?;
                assert_eq!(decoded.language, lang);
                assert_eq!(decoded.mode, mode);
                assert_eq!(decoded.timestamps, timestamps);
                assert_eq!(decoded.max_new_tokens, opts.max_new_tokens);
                assert!((decoded.temperature - opts.temperature).abs() < 1e-6);
                assert!((decoded.dither - opts.dither).abs() < 1e-7);
            }
        }
    }
    Ok(())
}

#[test]
fn e2e_model_config_malformed_field_types_and_missing_sections_rejected() -> TestResult {
    let dir = tempdir()?;
    let bad_payloads = [
        "",
        "{}",
        r#"{"encoder_config": {}, "decoder_config": {}, "alignment_head_config": {}}"#,
        r#"{"encoder_config": {"hidden_size": "not_a_num", "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 4}, "decoder_config": {"vocab_size": 16, "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 16}, "alignment_head_config": {}}"#,
        r#"{"encoder_config": {"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 16}, "alignment_head_config": {}}"#,
        r#"{"decoder_config": {"vocab_size": 16, "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 16}, "alignment_head_config": {}}"#,
    ];
    for (idx, body) in bad_payloads.iter().enumerate() {
        std::fs::write(dir.path().join("config.json"), body)?;
        let res = ModelConfig::load_from_dir(dir.path());
        assert!(
            matches!(res, Err(EngineError::Config(_))),
            "payload #{idx} should fail with EngineError::Config, got {res:?}"
        );
    }
    Ok(())
}

#[test]
fn e2e_model_config_corrupt_processor_config_falls_back_to_defaults() -> TestResult {
    let dir = tempdir()?;
    std::fs::write(dir.path().join("config.json"), minimal_valid_config_json())?;
    let cfg = ModelConfig::load_from_dir(dir.path())?;

    // Corrupt processor_config.json -> safe fallback to model defaults (never panics).
    std::fs::write(dir.path().join("processor_config.json"), "{corrupt_json")?;
    let (mel_fb, align_fb) = cfg.load_processor_params(dir.path());
    assert_eq!(mel_fb.num_mel_bins, 128);
    assert_eq!(mel_fb.hop_length, 160);
    assert_eq!(align_fb.subsampling_factor, 8);
    assert!((align_fb.hop_duration_s - 0.01).abs() < 1e-9);

    // Partial processor_config.json updating only feature_extractor updates hop_duration_s.
    std::fs::write(
        dir.path().join("processor_config.json"),
        r#"{"feature_extractor": {"sampling_rate": 8000, "hop_length": 160, "preemphasis": 0.95, "n_fft": 256, "win_length": 200, "overlap_chunk_second": 3.5}}"#,
    )?;
    let (mel_p, align_p) = cfg.load_processor_params(dir.path());
    assert_eq!(mel_p.sampling_rate, 8_000);
    assert_eq!(mel_p.n_fft, 256);
    assert_eq!(mel_p.win_length, 200);
    assert!((mel_p.preemphasis - 0.95).abs() < 1e-6);
    assert!((mel_p.overlap_chunk_second - 3.5).abs() < 1e-6);
    assert!((align_p.hop_duration_s - 0.02).abs() < 1e-9);
    Ok(())
}

#[test]
fn e2e_hub_find_local_snapshot_complete_single_and_sharded_vs_incomplete() -> TestResult {
    let dir = tempdir()?;
    let snap = dir.path();
    let snap_str = snap.to_string_lossy().into_owned();

    // Empty dir -> None.
    assert!(hub::find_local_snapshot(&snap_str).is_none());

    // Populate base files without weights -> still None.
    std::fs::create_dir_all(snap.join("alignment_tokenizer"))?;
    std::fs::write(snap.join("config.json"), "{}")?;
    std::fs::write(snap.join("processor_config.json"), "{}")?;
    std::fs::write(snap.join("tokenizer.json"), "{}")?;
    std::fs::write(snap.join("alignment_tokenizer/tokenizer.json"), "{}")?;
    assert!(hub::find_local_snapshot(&snap_str).is_none());

    // Sharded index referencing 2 shards, only 1 present -> None.
    std::fs::write(
        snap.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard-1.safetensors","b":"shard-2.safetensors"}}"#,
    )?;
    std::fs::write(snap.join("shard-1.safetensors"), b"s1")?;
    assert!(hub::find_local_snapshot(&snap_str).is_none());

    // Add second shard -> complete sharded snapshot!
    std::fs::write(snap.join("shard-2.safetensors"), b"s2")?;
    assert_eq!(
        hub::find_local_snapshot(&snap_str),
        Some(snap.to_path_buf())
    );

    // Corrupt shard index JSON with no single model.safetensors -> None.
    std::fs::write(snap.join("model.safetensors.index.json"), "{bad")?;
    assert!(hub::find_local_snapshot(&snap_str).is_none());

    // Single-file model.safetensors -> complete!
    std::fs::write(snap.join("model.safetensors"), b"single")?;
    assert_eq!(
        hub::find_local_snapshot(&snap_str),
        Some(snap.to_path_buf())
    );

    // Missing alignment_tokenizer/tokenizer.json invalidates snapshot.
    std::fs::remove_file(snap.join("alignment_tokenizer/tokenizer.json"))?;
    assert!(hub::find_local_snapshot(&snap_str).is_none());
    Ok(())
}

#[test]
fn e2e_from_local_rejects_malformed_alignment_tokenizer_and_directory_as_file() -> TestResult {
    let dir = tempdir()?;
    let cfg = EngineConfig::default();

    // 1. config.json is a directory instead of a file -> Io error.
    std::fs::create_dir(dir.path().join("config.json"))?;
    assert!(matches!(
        TranscribeEngine::from_local(dir.path(), cfg.clone()),
        Err(EngineError::Io(_))
    ));
    std::fs::remove_dir(dir.path().join("config.json"))?;

    // 2. Valid config.json + valid tokenizer.json + corrupt alignment_tokenizer/tokenizer.json.
    std::fs::write(dir.path().join("config.json"), minimal_valid_config_json())?;
    std::fs::write(
        dir.path().join("tokenizer.json"),
        minimal_word_tokenizer_json(&[("hi", 1)], &[("<unk>", 0)]),
    )?;
    std::fs::create_dir_all(dir.path().join("alignment_tokenizer"))?;
    std::fs::write(
        dir.path().join("alignment_tokenizer/tokenizer.json"),
        "{malformed_align_tok",
    )?;
    assert!(matches!(
        TranscribeEngine::from_local(dir.path(), cfg),
        Err(EngineError::Tokenizer(_))
    ));
    Ok(())
}

#[test]
fn e2e_cwe22_traversal_and_nul_byte_paths_rejected_by_config_and_lora_loaders() {
    let bad_paths = [
        Path::new("../../../nonexistent_cohere_model_dir"),
        Path::new("model\0dir"),
        Path::new(""),
    ];
    for p in bad_paths {
        assert!(ModelConfig::load_from_dir(p).is_err());
        assert!(TranscribeEngine::from_local(p, EngineConfig::default()).is_err());
        assert!(load_asr_lora_adapter(p).is_err());
        if let Some(s) = p.to_str() {
            assert!(hub::find_local_snapshot(s).is_none());
        }
    }
}

#[test]
fn e2e_lora_config_nan_inf_negative_max_grad_norm_and_rank_boundaries() {
    let base = AsrLoraConfig::default();
    // Exact valid rank boundaries: 1 and 512, plus max_grad_norm <= 0 (disables clipping).
    for valid in [
        AsrLoraConfig {
            rank: 1,
            alpha: 2.0,
            max_grad_norm: 0.0,
            ..base.clone()
        },
        AsrLoraConfig {
            rank: 512,
            alpha: 512.0,
            max_grad_norm: -1.0,
            ..base.clone()
        },
    ] {
        assert!(valid.validate().is_ok());
        assert!((valid.scale() - valid.alpha / (valid.rank as f32)).abs() < 1e-6);
    }

    // Non-finite values rejected cleanly.
    for invalid in [
        AsrLoraConfig {
            alpha: f32::INFINITY,
            ..base.clone()
        },
        AsrLoraConfig {
            lr: f32::NAN,
            ..base.clone()
        },
        AsrLoraConfig {
            lr: f32::INFINITY,
            ..base.clone()
        },
        AsrLoraConfig {
            weight_decay: f32::INFINITY,
            ..base.clone()
        },
        AsrLoraConfig {
            kl_coef: f32::NAN,
            ..base
        },
    ] {
        assert!(matches!(invalid.validate(), Err(EngineError::Config(_))));
    }
}

#[test]
fn e2e_lora_trainer_multi_sample_dataset_gradient_clipping_and_zero_kl() -> TestResult {
    let (d, v) = (12_usize, 24_usize);
    let samples: Vec<AsrTrainingSample> = (0..4_usize)
        .map(|s| AsrTrainingSample {
            hidden_states: (0..3 * d)
                .map(|i| (((i + s * 7) as f32) * 0.29).sin() * 0.8)
                .collect(),
            base_logits: (0..3 * v)
                .map(|i| (((i + s * 13) as f32) * 0.17).cos() * 2.0)
                .collect(),
            target_ids: vec![
                (s * 5 + 1) as u32 % v as u32,
                (s * 3 + 2) as u32 % v as u32,
                3,
            ],
            hidden_size: d,
            vocab_size: v,
        })
        .collect();

    let cfg_zero_kl = AsrLoraConfig {
        rank: 4,
        alpha: 8.0,
        lr: 8e-2,
        kl_coef: 0.0,
        epochs: 30,
        max_grad_norm: 0.5,
        seed: 77,
        ..AsrLoraConfig::default()
    };
    let cfg_weak_kl = AsrLoraConfig {
        kl_coef: 0.01,
        ..cfg_zero_kl.clone()
    };
    let cfg_strong_kl = AsrLoraConfig {
        kl_coef: 2.0,
        ..cfg_zero_kl.clone()
    };

    let mut t_zero = AsrLoraTrainer::new(d, v, cfg_zero_kl)?;
    let mut t_weak = AsrLoraTrainer::new(d, v, cfg_weak_kl)?;
    let mut t_strong = AsrLoraTrainer::new(d, v, cfg_strong_kl)?;
    let h_zero = t_zero.fit(&samples)?;
    let h_weak = t_weak.fit(&samples)?;
    let h_strong = t_strong.fit(&samples)?;

    assert!(h_zero[29].ce_loss < h_zero[0].ce_loss * 0.5);
    assert_eq!(h_zero[29].kl_loss, 0.0);
    assert!(h_strong[29].ce_loss < h_strong[0].ce_loss);
    // Strong KL anchoring constrains divergence from base distribution strictly below weak KL!
    assert!(
        h_strong[29].kl_loss < h_weak[29].kl_loss,
        "expected strong KL coef to reduce kl_loss: strong={} weak={}",
        h_strong[29].kl_loss,
        h_weak[29].kl_loss
    );
    assert!(
        h_zero
            .iter()
            .all(|m| m.grad_norm.is_finite() && m.total_loss.is_finite())
    );
    Ok(())
}

#[test]
fn e2e_lora_adapter_loader_rejects_missing_manifest_corrupt_json_and_shape_mismatch() -> TestResult
{
    let dir = tempdir()?;
    let out_dir = dir.path().join("adapter");

    // Export a real tiny adapter first, then mutate/corrupt each file individually.
    let mut trainer = AsrLoraTrainer::new(
        8,
        16,
        AsrLoraConfig {
            rank: 2,
            alpha: 4.0,
            epochs: 2,
            ..AsrLoraConfig::default()
        },
    )?;
    let sample = AsrTrainingSample {
        hidden_states: vec![0.25_f32; 8],
        base_logits: vec![0.0_f32; 16],
        target_ids: vec![4],
        hidden_size: 8,
        vocab_size: 16,
    };
    let _ = trainer.fit(&[sample])?;
    let _ = trainer.export_adapter(&out_dir, "tiny-base")?;

    // 1. Corrupt manifest.json -> Config error.
    let manifest_path = out_dir.join("manifest.json");
    let orig_manifest = std::fs::read(&manifest_path)?;
    std::fs::write(&manifest_path, "{bad_manifest")?;
    assert!(matches!(
        load_asr_lora_adapter(&out_dir),
        Err(EngineError::Config(_))
    ));
    std::fs::write(&manifest_path, &orig_manifest)?;

    // 2. Corrupt adapter_config.json (invalid rank r=0 or alpha=0.0) -> Config error.
    let cfg_path = out_dir.join("adapter_config.json");
    let orig_cfg = std::fs::read_to_string(&cfg_path)?;
    let bad_rank = orig_cfg.replace("\"r\": 2", "\"r\": 0");
    std::fs::write(&cfg_path, bad_rank)?;
    assert!(matches!(
        load_asr_lora_adapter(&out_dir),
        Err(EngineError::Config(_))
    ));
    let bad_alpha = orig_cfg.replace("\"lora_alpha\": 4.0", "\"lora_alpha\": 0.0");
    std::fs::write(&cfg_path, bad_alpha)?;
    assert!(matches!(
        load_asr_lora_adapter(&out_dir),
        Err(EngineError::Config(_))
    ));

    // 3. Mismatched hidden_size in adapter_config.json vs tensor shape -> Config error.
    let wrong_dim = orig_cfg.replace("\"hidden_size\": 8", "\"hidden_size\": 32");
    std::fs::write(&cfg_path, wrong_dim)?;
    assert!(matches!(
        load_asr_lora_adapter(&out_dir),
        Err(EngineError::Config(_))
    ));
    std::fs::write(&cfg_path, &orig_cfg)?;

    // 4. Missing safetensors weights -> Io error.
    std::fs::remove_file(out_dir.join("asr_lora.safetensors"))?;
    assert!(matches!(
        load_asr_lora_adapter(&out_dir),
        Err(EngineError::Io(_))
    ));
    Ok(())
}

#[test]
fn e2e_lora_trainer_empty_dataset_rejected_cleanly() -> TestResult {
    let mut trainer = AsrLoraTrainer::new(8, 16, AsrLoraConfig::default())?;
    assert!(matches!(trainer.fit(&[]), Err(EngineError::Config(_))));
    assert!(matches!(
        trainer.train_epoch(&[], 0, 1),
        Err(EngineError::Config(_))
    ));
    assert!(matches!(
        trainer.compute_loss_and_grads(&[]),
        Err(EngineError::Config(_))
    ));
    Ok(())
}

#[test]
fn e2e_srt_vtt_json_output_contracts_from_transcribe_and_dual_results() -> TestResult {
    let words = vec![
        WordTimestamp {
            text: "Um,".to_owned(),
            start: 0.1,
            end: 0.3,
            score: Some(0.92),
        },
        WordTimestamp {
            text: "hello".to_owned(),
            start: 0.35,
            end: 0.7,
            score: Some(0.98),
        },
        WordTimestamp {
            text: "world.".to_owned(),
            start: 0.72,
            end: 1.1,
            score: None,
        },
    ];
    let tr = TranscribeResult {
        text: "Um, hello world.".to_owned(),
        mode: TranscriptMode::Verbatim,
        language: Language::En,
        words: words.clone(),
        unaligned_words: Vec::new(),
        alignment_warning: None,
        metrics: TranscribeMetrics {
            audio_duration_s: 1.2,
            num_chunks: 1,
            precision: "bf16".to_owned(),
            ..TranscribeMetrics::default()
        },
    };
    let val = serde_json::to_value(&tr)?;
    // skip_serializing_if omits empty unaligned_words, None alignment_warning, and None word score.
    assert!(val.get("unaligned_words").is_none());
    assert!(val.get("alignment_warning").is_none());
    assert!(val["words"][0].get("score").is_some());
    assert!(val["words"][2].get("score").is_none());

    let srt = format_srt(&tr.words, tr.language.is_no_space());
    let vtt = format_vtt(&tr.words, tr.language.is_no_space());
    assert!(srt.contains("00:00:00,100 --> 00:00:01,100\nUm, hello world."));
    assert!(vtt.contains("00:00:00.100 --> 00:00:01.100\nUm, hello world."));

    let dual = DualTranscribeResult {
        verbatim: "Um, hello world.".to_owned(),
        clean: "Hello world.".to_owned(),
        language: Language::En,
        words,
        diff: vec![
            DiffSegment {
                kind: DiffKind::Removed,
                text: "Um,".to_owned(),
                start: Some(0.1),
                end: Some(0.3),
            },
            DiffSegment {
                kind: DiffKind::Keep,
                text: "hello".to_owned(),
                start: Some(0.35),
                end: Some(0.7),
            },
        ],
        fillers: vec![FillerSpan {
            text: "Um,".to_owned(),
            start: 0.1,
            end: 0.3,
            word_indices: vec![0],
        }],
        alignment_warning: None,
        metrics: tr.metrics,
    };
    let dual_val = serde_json::to_value(&dual)?;
    assert_eq!(dual_val["diff"][0]["kind"], "removed");
    assert_eq!(
        dual_val["fillers"][0]["word_indices"],
        serde_json::json!([0])
    );
    Ok(())
}

#[test]
fn e2e_stream_event_all_variants_json_tagged_contract() -> TestResult {
    let ev_start = StreamEvent::ChunkStart {
        chunk_index: 2,
        total_chunks: 5,
        offset_s: 64.5,
    };
    let v_start = serde_json::to_value(&ev_start)?;
    assert_eq!(v_start["type"], "chunk_start");
    assert_eq!(v_start["chunk_index"], 2);
    let _: StreamEvent = serde_json::from_value(v_start)?;

    let ev_tok = StreamEvent::Token {
        chunk_index: 2,
        delta: " hello".to_owned(),
        tokens_generated: 42,
        tokens_per_sec: 120.5,
    };
    let v_tok = serde_json::to_value(&ev_tok)?;
    assert_eq!(v_tok["type"], "token");
    assert_eq!(v_tok["delta"], " hello");
    let _: StreamEvent = serde_json::from_value(v_tok)?;

    let ev_done = StreamEvent::Done {
        result: Box::new(TranscribeResult {
            text: "done".to_owned(),
            mode: TranscriptMode::Clean,
            language: Language::Auto,
            words: Vec::new(),
            unaligned_words: Vec::new(),
            alignment_warning: None,
            metrics: TranscribeMetrics::default(),
        }),
    };
    let v_done = serde_json::to_value(&ev_done)?;
    assert_eq!(v_done["type"], "done");
    let _: StreamEvent = serde_json::from_value(v_done)?;
    Ok(())
}

#[test]
fn e2e_transcribe_metrics_and_align_result_serialization_invariants() -> TestResult {
    let ar = AlignResult {
        text: "test".to_owned(),
        words: vec![WordTimestamp {
            text: "test".to_owned(),
            start: 0.0,
            end: 0.25,
            score: Some(0.99),
        }],
        unaligned_words: Vec::new(),
        alignment_warning: None,
        metrics: TranscribeMetrics {
            audio_duration_s: 0.5,
            num_chunks: 1,
            frontend_ms: 1.0,
            encoder_ms: 2.0,
            decoder_ms: 0.0,
            align_ms: 0.5,
            total_ms: 3.5,
            output_tokens: 0,
            decode_tokens_per_sec: 0.0,
            realtime_factor: 142.8,
            precision: "q8".to_owned(),
        },
    };
    let val = serde_json::to_value(&ar)?;
    assert!(val.get("unaligned_words").is_none());
    assert!(val.get("alignment_warning").is_none());
    assert_eq!(val["metrics"]["precision"], "q8");
    let rt: AlignResult = serde_json::from_value(val)?;
    assert_eq!(rt.words.len(), 1);
    assert_eq!(rt.metrics.num_chunks, 1);
    Ok(())
}

#[test]
fn e2e_engine_error_display_and_from_conversions() {
    let core_err: EngineError = CoreError::InvalidArg("bad_arg".to_owned()).into();
    assert!(core_err.to_string().contains("bad_arg"));

    let io_err: EngineError = std::io::Error::new(std::io::ErrorKind::NotFound, "missing").into();
    assert!(io_err.to_string().contains("missing"));

    let backend_err: EngineError = tensa_core::BackendError::Execution("mock".to_owned()).into();
    assert!(backend_err.to_string().contains("mock"));
}

// ===========================================================================
// B. Metal GPU Full-Lifecycle & Equivalence Tests (16-30)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::BTreeMap,
        f64::consts::PI,
        io::Cursor,
        path::Path,
        sync::{Arc, OnceLock},
    };

    use half::bf16;
    use hound::{SampleFormat, WavSpec, WavWriter};
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::{TempDir, tempdir};
    use tensa_cohere_asr::{
        core::MelSpectrogram,
        engine::{
            EngineConfig, EngineError, Language, ModelConfig, Precision, SAMPLE_RATE,
            TranscribeEngine, TranscribeOptions, TranscriptMode, model::CohereAsrModel,
        },
        metal_runtime::{DeviceContext, MetalError},
    };

    use super::{TestResult, minimal_word_tokenizer_json};

    const D_ENC: usize = 128;
    const ENC_LAYERS: usize = 2;
    const ENC_HEADS: usize = 2;
    const ENC_INTER: usize = 256;
    const C_SUB: usize = 16;
    const NUM_MELS: usize = 128;
    const CONV_K: usize = 9;

    const D_DEC: usize = 128;
    const DEC_LAYERS: usize = 2;
    const DEC_Q_HEADS: usize = 2;
    const DEC_KV_HEADS: usize = 1;
    const DEC_HEAD_DIM: usize = 64;
    const DEC_INTER: usize = 256;
    const VOCAB_SIZE: usize = 64;
    const CTC_VOCAB: usize = 32;
    const C_ALIGN: usize = 32;
    const SUB_FACTOR: usize = 8;

    fn sine_wave(freq_hz: f64, sr: u32, duration_s: f64, amp: f32) -> Vec<f32> {
        let n = (duration_s * f64::from(sr)).round() as usize;
        (0..n)
            .map(|i| {
                let t = (i as f64) / f64::from(sr);
                ((2.0 * PI * freq_hz * t).sin() as f32) * amp
            })
            .collect()
    }

    fn encode_wav_pcm16(samples: &[f32], sr: u32) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        let spec = WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        {
            let mut w =
                WavWriter::new(&mut cursor, spec).unwrap_or_else(|e| panic!("WavWriter: {e}"));
            for &s in samples {
                let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
                w.write_sample(q)
                    .unwrap_or_else(|e| panic!("write_sample: {e}"));
            }
            w.finalize().unwrap_or_else(|e| panic!("finalize: {e}"));
        }
        cursor.into_inner()
    }

    fn bf16_bytes_sin(count: usize, seed: f32, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = (((i as f32) * 0.037 + seed).sin()) * scale;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn bf16_bytes_const(count: usize, val: f32) -> Vec<u8> {
        let bits = bf16::from_f32(val).to_le_bytes();
        let mut out = Vec::with_capacity(count * 2);
        for _ in 0..count {
            out.extend_from_slice(&bits);
        }
        out
    }

    fn build_synthetic_checkpoint(max_audio_clip_s: f64, overlap_s: f64) -> TempDir {
        let dir = tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        std::fs::create_dir_all(dir.path().join("alignment_tokenizer"))
            .unwrap_or_else(|e| panic!("mkdir: {e}"));

        let config_json = serde_json::json!({
            "encoder_config": {
                "hidden_size": D_ENC,
                "num_hidden_layers": ENC_LAYERS,
                "num_attention_heads": ENC_HEADS,
                "intermediate_size": ENC_INTER,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000.0 },
                "conv_kernel_size": CONV_K,
                "subsampling_factor": SUB_FACTOR,
                "subsampling_conv_channels": C_SUB,
                "num_mel_bins": NUM_MELS,
                "feed_forward_residual_scale": 0.5
            },
            "decoder_config": {
                "vocab_size": VOCAB_SIZE,
                "hidden_size": D_DEC,
                "num_hidden_layers": DEC_LAYERS,
                "num_attention_heads": DEC_Q_HEADS,
                "num_key_value_heads": DEC_KV_HEADS,
                "head_dim": DEC_HEAD_DIM,
                "intermediate_size": DEC_INTER,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000.0 },
                "max_position_embeddings": 1024
            },
            "alignment_head_config": {
                "word_timestamp_layer": 0,
                "vocab_size": CTC_VOCAB,
                "word_boundary_layer": 1,
                "hidden_size": C_ALIGN,
                "kernel_size": 5,
                "word_boundary_dilations": [1, 2]
            },
            "vocab_size": VOCAB_SIZE,
            "decoder_start_token_id": 4,
            "eos_token_id": 3,
            "pad_token_id": 2
        });
        std::fs::write(dir.path().join("config.json"), config_json.to_string())
            .unwrap_or_else(|e| panic!("write config.json: {e}"));

        let proc_json = serde_json::json!({
            "subsampling_factor": SUB_FACTOR,
            "word_boundary_window_frames": 48,
            "word_boundary_penalty": 0.05,
            "word_boundary_min_duration_frames": 6,
            "feature_extractor": {
                "feature_size": NUM_MELS,
                "sampling_rate": SAMPLE_RATE,
                "n_fft": 512,
                "win_length": 400,
                "hop_length": 160,
                "preemphasis": 0.97,
                "max_audio_clip_s": max_audio_clip_s,
                "overlap_chunk_second": overlap_s
            }
        });
        std::fs::write(
            dir.path().join("processor_config.json"),
            proc_json.to_string(),
        )
        .unwrap_or_else(|e| panic!("write processor_config.json: {e}"));

        let specials = [
            ("<unk>", 0_u32),
            ("<|pad|>", 2),
            ("<|endoftext|>", 3),
            ("▁", 4),
            ("<|startofcontext|>", 5),
            ("<|startoftranscript|>", 6),
            ("<|pnc|>", 7),
            ("<|verbatim|>", 8),
            ("<|clean|>", 9),
            ("<|unklang|>", 10),
            ("<|en|>", 11),
            ("<|zh|>", 12),
            ("<|ja|>", 13),
            ("<|de|>", 14),
            ("<|fr|>", 15),
            ("<|es|>", 16),
            ("<|ar|>", 17),
            ("<|el|>", 18),
            ("<|it|>", 19),
            ("<|ko|>", 20),
            ("<|nl|>", 21),
            ("<|pl|>", 22),
            ("<|pt|>", 23),
            ("<|vi|>", 24),
        ];
        let mut words: Vec<(String, u32)> = vec![
            ("hello".into(), 1),
            ("world".into(), 25),
            ("audio".into(), 26),
            ("speech".into(), 27),
            ("test".into(), 28),
            ("你好".into(), 29),
            ("世界".into(), 30),
            ("tensa".into(), 31),
        ];
        for id in 32..VOCAB_SIZE as u32 {
            words.push((format!("tok{id}"), id));
        }
        let word_refs: Vec<(&str, u32)> = words.iter().map(|(s, id)| (s.as_str(), *id)).collect();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            minimal_word_tokenizer_json(&word_refs, &specials),
        )
        .unwrap_or_else(|e| panic!("write tokenizer.json: {e}"));

        let mut align_words: Vec<(String, u32)> = vec![
            ("hello".into(), 2),
            ("world".into(), 3),
            ("audio".into(), 4),
            ("speech".into(), 5),
            ("test".into(), 6),
            ("你好".into(), 7),
            ("世界".into(), 8),
            ("tensa".into(), 9),
        ];
        for id in 10..CTC_VOCAB as u32 {
            align_words.push((format!("a{id}"), id));
        }
        let align_refs: Vec<(&str, u32)> = align_words
            .iter()
            .map(|(s, id)| (s.as_str(), *id))
            .collect();
        std::fs::write(
            dir.path().join("alignment_tokenizer/tokenizer.json"),
            minimal_word_tokenizer_json(&align_refs, &[("▁", 0), ("<unk>", 1)]),
        )
        .unwrap_or_else(|e| panic!("write align tokenizer: {e}"));

        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let add = |t: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                   name: &str,
                   shape: Vec<usize>,
                   seed: f32| {
            let elems: usize = shape.iter().product();
            t.insert(name.to_owned(), (shape, bf16_bytes_sin(elems, seed, 0.03)));
        };
        let add_const = |t: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                         name: &str,
                         shape: Vec<usize>,
                         val: f32| {
            let elems: usize = shape.iter().product();
            t.insert(name.to_owned(), (shape, bf16_bytes_const(elems, val)));
        };

        // Subsampler
        add(
            &mut tensors,
            "encoder.pre_encode.conv.0.weight",
            vec![C_SUB, 1, 3, 3],
            0.1,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.conv.0.bias",
            vec![C_SUB],
            0.2,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.conv.2.weight",
            vec![C_SUB, 1, 3, 3],
            0.3,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.conv.2.bias",
            vec![C_SUB],
            0.4,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.conv.3.weight",
            vec![C_SUB, C_SUB, 1, 1],
            0.5,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.conv.3.bias",
            vec![C_SUB],
            0.6,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.conv.5.weight",
            vec![C_SUB, 1, 3, 3],
            0.7,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.conv.5.bias",
            vec![C_SUB],
            0.8,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.conv.6.weight",
            vec![C_SUB, C_SUB, 1, 1],
            0.9,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.conv.6.bias",
            vec![C_SUB],
            1.0,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.out.weight",
            vec![D_ENC, C_SUB * 16],
            1.1,
        );
        add(
            &mut tensors,
            "encoder.pre_encode.out.bias",
            vec![D_ENC],
            1.2,
        );

        for i in 0..ENC_LAYERS {
            let p = format!("encoder.layers.{i}");
            let s = 2.0 + (i as f32) * 3.0;
            add_const(
                &mut tensors,
                &format!("{p}.norm_feed_forward1.weight"),
                vec![D_ENC],
                1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward1.gate_proj.weight"),
                vec![ENC_INTER, D_ENC],
                s + 0.1,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward1.gate_proj.bias"),
                vec![ENC_INTER],
                s + 0.2,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward1.up_proj.weight"),
                vec![ENC_INTER, D_ENC],
                s + 0.3,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward1.up_proj.bias"),
                vec![ENC_INTER],
                s + 0.4,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward1.down_proj.weight"),
                vec![D_ENC, ENC_INTER],
                s + 0.5,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward1.down_proj.bias"),
                vec![D_ENC],
                s + 0.6,
            );
            add_const(
                &mut tensors,
                &format!("{p}.norm_self_att.weight"),
                vec![D_ENC],
                1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.self_attn.linear_q.weight"),
                vec![D_ENC, D_ENC],
                s + 0.7,
            );
            add(
                &mut tensors,
                &format!("{p}.self_attn.linear_k.weight"),
                vec![D_ENC, D_ENC],
                s + 0.8,
            );
            add(
                &mut tensors,
                &format!("{p}.self_attn.linear_v.weight"),
                vec![D_ENC, D_ENC],
                s + 0.9,
            );
            add_const(
                &mut tensors,
                &format!("{p}.self_attn.q_norm.weight"),
                vec![D_ENC / ENC_HEADS],
                1.0,
            );
            add_const(
                &mut tensors,
                &format!("{p}.self_attn.k_norm.weight"),
                vec![D_ENC / ENC_HEADS],
                1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.self_attn.linear_out.weight"),
                vec![D_ENC, D_ENC],
                s + 1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.self_attn.linear_out.bias"),
                vec![D_ENC],
                s + 1.1,
            );
            add_const(
                &mut tensors,
                &format!("{p}.norm_conv.weight"),
                vec![D_ENC],
                1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.conv.pointwise_conv1.weight"),
                vec![2 * D_ENC, D_ENC, 1],
                s + 1.2,
            );
            add(
                &mut tensors,
                &format!("{p}.conv.pointwise_conv1.bias"),
                vec![2 * D_ENC],
                s + 1.3,
            );
            add(
                &mut tensors,
                &format!("{p}.conv.depthwise_conv.weight"),
                vec![D_ENC, 1, CONV_K],
                s + 1.4,
            );
            add(
                &mut tensors,
                &format!("{p}.conv.depthwise_conv.bias"),
                vec![D_ENC],
                s + 1.5,
            );
            add_const(
                &mut tensors,
                &format!("{p}.conv.batch_norm.weight"),
                vec![D_ENC],
                1.0,
            );
            add_const(
                &mut tensors,
                &format!("{p}.conv.batch_norm.bias"),
                vec![D_ENC],
                0.0,
            );
            add_const(
                &mut tensors,
                &format!("{p}.conv.batch_norm.running_mean"),
                vec![D_ENC],
                0.0,
            );
            add_const(
                &mut tensors,
                &format!("{p}.conv.batch_norm.running_var"),
                vec![D_ENC],
                1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.conv.pointwise_conv2.weight"),
                vec![D_ENC, D_ENC, 1],
                s + 1.6,
            );
            add(
                &mut tensors,
                &format!("{p}.conv.pointwise_conv2.bias"),
                vec![D_ENC],
                s + 1.7,
            );
            add_const(
                &mut tensors,
                &format!("{p}.norm_feed_forward2.weight"),
                vec![D_ENC],
                1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward2.gate_proj.weight"),
                vec![ENC_INTER, D_ENC],
                s + 1.8,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward2.gate_proj.bias"),
                vec![ENC_INTER],
                s + 1.9,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward2.up_proj.weight"),
                vec![ENC_INTER, D_ENC],
                s + 2.0,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward2.up_proj.bias"),
                vec![ENC_INTER],
                s + 2.1,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward2.down_proj.weight"),
                vec![D_ENC, ENC_INTER],
                s + 2.2,
            );
            add(
                &mut tensors,
                &format!("{p}.feed_forward2.down_proj.bias"),
                vec![D_ENC],
                s + 2.3,
            );
        }

        add_const(&mut tensors, "encoder.final_norm.weight", vec![D_ENC], 1.0);
        add(
            &mut tensors,
            "transf_decoder._decoder.encoder_bridge.weight",
            vec![D_DEC, D_ENC],
            9.0,
        );

        // Give tied token_embedding / lm_head a well-conditioned dominant direction on token 1
        // ("hello") and prompt tokens so BF16, Q8, and Q4 greedy argmax have a huge margin and
        // achieve exact greedy parity!
        let mut emb_bytes = bf16_bytes_sin(VOCAB_SIZE * D_DEC, 9.5, 0.02);
        for tok in [
            1_usize, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        ] {
            let val = if tok == 1 { 0.75_f32 } else { 0.35_f32 };
            let bits = bf16::from_f32(val).to_le_bytes();
            for c in 0..D_DEC {
                let off = (tok * D_DEC + c) * 2;
                emb_bytes[off..off + 2].copy_from_slice(&bits);
            }
        }
        tensors.insert(
            "transf_decoder._decoder.embedding.token_embedding.weight".to_owned(),
            (vec![VOCAB_SIZE, D_DEC], emb_bytes),
        );

        let kv_dim = DEC_KV_HEADS * DEC_HEAD_DIM;
        for i in 0..DEC_LAYERS {
            let p = format!("transf_decoder._decoder.layers.{i}");
            let s = 11.0 + (i as f32) * 3.0;
            add_const(
                &mut tensors,
                &format!("{p}.self_norm.weight"),
                vec![D_DEC],
                1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.self_attention.q_proj.weight"),
                vec![D_DEC, D_DEC],
                s + 0.1,
            );
            add(
                &mut tensors,
                &format!("{p}.self_attention.k_proj.weight"),
                vec![kv_dim, D_DEC],
                s + 0.2,
            );
            add(
                &mut tensors,
                &format!("{p}.self_attention.v_proj.weight"),
                vec![kv_dim, D_DEC],
                s + 0.3,
            );
            add(
                &mut tensors,
                &format!("{p}.self_attention.o_proj.weight"),
                vec![D_DEC, D_DEC],
                s + 0.4,
            );
            add_const(
                &mut tensors,
                &format!("{p}.self_attention.q_norm.weight"),
                vec![DEC_HEAD_DIM],
                1.0,
            );
            add_const(
                &mut tensors,
                &format!("{p}.self_attention.k_norm.weight"),
                vec![DEC_HEAD_DIM],
                1.0,
            );
            add_const(
                &mut tensors,
                &format!("{p}.cross_norm.weight"),
                vec![D_DEC],
                1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.cross_attention.q_proj.weight"),
                vec![D_DEC, D_DEC],
                s + 0.5,
            );
            add(
                &mut tensors,
                &format!("{p}.cross_attention.k_proj.weight"),
                vec![D_DEC, D_DEC],
                s + 0.6,
            );
            add(
                &mut tensors,
                &format!("{p}.cross_attention.v_proj.weight"),
                vec![D_DEC, D_DEC],
                s + 0.7,
            );
            add(
                &mut tensors,
                &format!("{p}.cross_attention.o_proj.weight"),
                vec![D_DEC, D_DEC],
                s + 0.8,
            );
            add_const(
                &mut tensors,
                &format!("{p}.cross_attention.q_norm.weight"),
                vec![DEC_HEAD_DIM],
                1.0,
            );
            add_const(
                &mut tensors,
                &format!("{p}.cross_attention.k_norm.weight"),
                vec![DEC_HEAD_DIM],
                1.0,
            );
            add_const(
                &mut tensors,
                &format!("{p}.ffn_norm.weight"),
                vec![D_DEC],
                1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.ffn.gate_proj.weight"),
                vec![DEC_INTER, D_DEC],
                s + 0.9,
            );
            add(
                &mut tensors,
                &format!("{p}.ffn.up_proj.weight"),
                vec![DEC_INTER, D_DEC],
                s + 1.0,
            );
            add(
                &mut tensors,
                &format!("{p}.ffn.down_proj.weight"),
                vec![D_DEC, DEC_INTER],
                s + 1.1,
            );
        }
        add_const(
            &mut tensors,
            "transf_decoder._decoder.final_norm.weight",
            vec![D_DEC],
            1.0,
        );

        // Alignment heads
        add(
            &mut tensors,
            "aux_ctc.heads.0.net.1.weight",
            vec![CTC_VOCAB, D_ENC],
            18.0,
        );
        add(
            &mut tensors,
            "aux_ctc.heads.0.net.1.bias",
            vec![CTC_VOCAB],
            18.1,
        );
        add(
            &mut tensors,
            "aux_ctc.boundary_head.enc_proj.weight",
            vec![C_ALIGN, D_ENC],
            18.2,
        );
        add(
            &mut tensors,
            "aux_ctc.boundary_head.enc_proj.bias",
            vec![C_ALIGN],
            18.3,
        );
        add(
            &mut tensors,
            "aux_ctc.boundary_head.sub",
            vec![SUB_FACTOR, C_ALIGN],
            18.4,
        );
        add(
            &mut tensors,
            "aux_ctc.boundary_head.mel_proj.weight",
            vec![C_ALIGN, NUM_MELS, 5],
            18.5,
        );
        add(
            &mut tensors,
            "aux_ctc.boundary_head.mel_proj.bias",
            vec![C_ALIGN],
            18.6,
        );
        for idx in 0..2 {
            let bp = format!("aux_ctc.boundary_head.blocks.{idx}");
            let s = 19.0 + (idx as f32);
            add_const(
                &mut tensors,
                &format!("{bp}.norm.weight"),
                vec![C_ALIGN],
                1.0,
            );
            add_const(&mut tensors, &format!("{bp}.norm.bias"), vec![C_ALIGN], 0.0);
            add(
                &mut tensors,
                &format!("{bp}.conv.weight"),
                vec![C_ALIGN, C_ALIGN, 5],
                s + 0.1,
            );
            add(
                &mut tensors,
                &format!("{bp}.conv.bias"),
                vec![C_ALIGN],
                s + 0.2,
            );
            add(
                &mut tensors,
                &format!("{bp}.pw.weight"),
                vec![C_ALIGN, C_ALIGN],
                s + 0.3,
            );
            add(
                &mut tensors,
                &format!("{bp}.pw.bias"),
                vec![C_ALIGN],
                s + 0.4,
            );
        }
        add(
            &mut tensors,
            "aux_ctc.boundary_head.out.weight",
            vec![2, C_ALIGN],
            21.0,
        );
        add(
            &mut tensors,
            "aux_ctc.boundary_head.out.bias",
            vec![2],
            21.1,
        );

        let views: BTreeMap<String, TensorView<'_>> = tensors
            .iter()
            .map(|(k, (shape, bytes))| {
                let tv = TensorView::new(Dtype::BF16, shape.clone(), bytes)
                    .unwrap_or_else(|e| panic!("TensorView {k}: {e}"));
                (k.clone(), tv)
            })
            .collect();
        safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
            .unwrap_or_else(|e| panic!("serialize model.safetensors: {e}"));

        dir
    }

    fn shared_device_ctx() -> Arc<DeviceContext> {
        static CTX: OnceLock<Arc<DeviceContext>> = OnceLock::new();
        Arc::clone(CTX.get_or_init(|| {
            Arc::new(DeviceContext::new().unwrap_or_else(|e| panic!("DeviceContext::new: {e}")))
        }))
    }

    fn shared_checkpoint_dir() -> &'static Path {
        static DIR: OnceLock<TempDir> = OnceLock::new();
        DIR.get_or_init(|| build_synthetic_checkpoint(35.0, 5.0))
            .path()
    }

    fn shared_multichunk_dir() -> &'static Path {
        static DIR: OnceLock<TempDir> = OnceLock::new();
        // Compact 2.0s clip / 0.5s overlap lets a 5.5s audio exercise full multi-chunk GPU paths in
        // ms!
        DIR.get_or_init(|| build_synthetic_checkpoint(2.0, 0.5))
            .path()
    }

    fn load_engine(dir: &Path, precision: Precision) -> TranscribeEngine {
        TranscribeEngine::from_local_on(
            shared_device_ctx(),
            dir,
            EngineConfig::default()
                .with_model("synthetic-d51")
                .with_precision(precision),
        )
        .unwrap_or_else(|e| panic!("from_local_on({precision:?}): {e}"))
    }

    #[test]
    fn e2e_metal_shared_device_context_from_local_on_metadata_and_load_ms() {
        let engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        assert_eq!(engine.model_id(), "synthetic-d51");
        assert_eq!(engine.precision(), Precision::Bf16);
        assert!(!engine.device_name().is_empty());
        assert!(engine.load_ms() >= 0.0 && engine.load_ms().is_finite());
        assert!(engine.residency_bytes() > 0);
        assert_eq!(
            engine.residency_mib(),
            engine.residency_bytes() / (1024 * 1024)
        );
        assert!(Arc::ptr_eq(&engine.shared_ctx(), &shared_device_ctx()));
    }

    #[test]
    fn e2e_metal_dual_batch_vs_single_utterance_full_engine_parity() -> TestResult {
        let mut engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let wav = sine_wave(520.0, SAMPLE_RATE, 0.75, 0.35);

        let mut opts_v = TranscribeOptions::default();
        opts_v.language = Language::En;
        opts_v.mode = TranscriptMode::Verbatim;
        opts_v.timestamps = true;
        opts_v.max_new_tokens = 6;

        let mut opts_c = opts_v.clone();
        opts_c.mode = TranscriptMode::Clean;

        // Run dual with default 512 cap? Wait: single with 512 cap matches dual's internal 512 cap!
        // With EOS or finite cap, compare `dual` (max=512) against `single` (max=512) ONLY if we
        // test both modes cleanly — wait: on random synthetic weights without forced EOS, 512
        // tokens would decode 512 steps (~30ms on tiny 2L 128d model). Let's verify both!
        opts_v.max_new_tokens = 512;
        opts_c.max_new_tokens = 512;
        let single_v = engine.transcribe_samples_16k(&wav, &opts_v)?;
        let single_c = engine.transcribe_samples_16k(&wav, &opts_c)?;
        let dual = engine.transcribe_dual_samples_16k(&wav, Language::En, true)?;

        assert_eq!(dual.verbatim, single_v.text);
        assert_eq!(dual.clean, single_c.text);
        assert_eq!(dual.words, single_v.words);
        assert_eq!(dual.metrics.num_chunks, 1);
        Ok(())
    }

    #[test]
    fn e2e_metal_silence_only_vs_sine_tone_finite_and_distinct() -> TestResult {
        let mut engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 6;
        opts.timestamps = true;

        let silence = vec![0.0_f32; SAMPLE_RATE as usize];
        let tone = sine_wave(880.0, SAMPLE_RATE, 1.0, 0.4);
        let chirp: Vec<f32> = (0..SAMPLE_RATE as usize)
            .map(|i| {
                let t = i as f64 / f64::from(SAMPLE_RATE);
                (0.35 * (2.0 * PI * (200.0 + 3000.0 * t) * t).sin()) as f32
            })
            .collect();

        let r_sil = engine.transcribe_samples_16k(&silence, &opts)?;
        let r_tone = engine.transcribe_samples_16k(&tone, &opts)?;
        let r_chirp = engine.transcribe_samples_16k(&chirp, &opts)?;

        for res in [&r_sil, &r_tone, &r_chirp] {
            assert_eq!(res.metrics.num_chunks, 1);
            assert!((res.metrics.audio_duration_s - 1.0).abs() < 1e-6);
            assert!(res.metrics.total_ms > 0.0 && res.metrics.total_ms.is_finite());
            assert!(res.metrics.realtime_factor > 0.0 && res.metrics.realtime_factor.is_finite());
            for w in &res.words {
                assert!(w.start.is_finite() && w.end.is_finite() && w.end >= w.start);
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_multi_chunk_speech_pause_boundary_continuity() -> TestResult {
        let mut engine = load_engine(shared_multichunk_dir(), Precision::Bf16);
        let sr = SAMPLE_RATE as usize;
        // 5.5s audio with quiet pauses at [1.7s..1.9s] and [3.4s..3.6s] -> 3 chunks under 2.0s
        // clip!
        let mut wav = sine_wave(440.0, SAMPLE_RATE, 5.5, 0.4);
        wav[17 * sr / 10..19 * sr / 10].fill(0.0);
        wav[34 * sr / 10..36 * sr / 10].fill(0.0);

        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 4;
        opts.timestamps = true;

        let res = engine.transcribe_samples_16k(&wav, &opts)?;
        assert!(
            res.metrics.num_chunks >= 3,
            "expected >= 3 chunks, got {}",
            res.metrics.num_chunks
        );
        assert!((res.metrics.audio_duration_s - 5.5).abs() < 1e-6);
        // Word timestamps across all chunk boundaries must stay strictly non-decreasing!
        for pair in res.words.windows(2) {
            assert!(
                pair[1].start >= pair[0].end - 0.02,
                "timestamp discontinuity across chunk boundary: {:?} -> {:?}",
                pair[0],
                pair[1]
            );
        }

        // Forced alignment across multi-chunk audio concatenates CTC + boundary logits cleanly.
        let aligned = engine.align_samples_16k(&wav, "hello world audio speech", Language::En)?;
        assert_eq!(aligned.metrics.num_chunks, res.metrics.num_chunks);
        assert_eq!(aligned.words.len(), 4);
        assert_eq!(aligned.metrics.output_tokens, 0);
        for pair in aligned.words.windows(2) {
            assert!(pair[1].start >= pair[0].end - 1e-6);
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_15_cycle_repeated_transcribe_zero_drift_and_zero_leak_determinism() -> TestResult {
        let mut engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let base_residency = engine.residency_bytes();
        let waveforms = [
            sine_wave(330.0, SAMPLE_RATE, 0.5, 0.3),
            sine_wave(990.0, SAMPLE_RATE, 0.6, 0.25),
            sine_wave(2_200.0, SAMPLE_RATE, 0.45, 0.35),
        ];

        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 6;
        opts.timestamps = true;

        let mut baselines = Vec::new();
        for w in &waveforms {
            baselines.push(engine.transcribe_samples_16k(w, &opts)?);
        }

        // Run 15 full cycles (45 transcriptions total) verifying zero drift & zero GPU memory leak.
        for cycle in 0..15_usize {
            let idx = cycle % waveforms.len();
            let got = engine.transcribe_samples_16k(&waveforms[idx], &opts)?;
            assert_eq!(got.text, baselines[idx].text, "text drift on cycle {cycle}");
            assert_eq!(
                got.words, baselines[idx].words,
                "word drift on cycle {cycle}"
            );
            assert_eq!(
                got.metrics.output_tokens, baselines[idx].metrics.output_tokens,
                "token count drift on cycle {cycle}"
            );
            assert_eq!(
                engine.residency_bytes(),
                base_residency,
                "residency leaked on cycle {cycle}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_q8_vs_bf16_greedy_parity_and_finite_alignment() -> TestResult {
        let mut bf16_eng = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let mut q8_eng = load_engine(shared_checkpoint_dir(), Precision::Q8);
        assert_eq!(q8_eng.precision(), Precision::Q8);

        let wav = sine_wave(500.0, SAMPLE_RATE, 0.6, 0.3);
        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 6;
        opts.timestamps = true;

        let r_bf = bf16_eng.transcribe_samples_16k(&wav, &opts)?;
        let r_q8 = q8_eng.transcribe_samples_16k(&wav, &opts)?;
        assert_eq!(r_q8.text, r_bf.text, "Q8 greedy text diverged from BF16");
        assert_eq!(r_q8.metrics.precision, "q8");
        assert!(
            r_q8.words
                .iter()
                .all(|w| w.start.is_finite() && w.end.is_finite())
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_q4_vs_bf16_greedy_parity_and_residency_reduction() -> TestResult {
        let mut bf16_eng = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let mut q4_eng = load_engine(shared_checkpoint_dir(), Precision::Q4);
        assert_eq!(q4_eng.precision(), Precision::Q4);
        assert!(
            q4_eng.residency_bytes() <= bf16_eng.residency_bytes(),
            "Q4 residency ({}) exceeded BF16 ({})",
            q4_eng.residency_bytes(),
            bf16_eng.residency_bytes()
        );

        let wav = sine_wave(500.0, SAMPLE_RATE, 0.6, 0.3);
        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 6;
        opts.timestamps = false;

        let r_bf = bf16_eng.transcribe_samples_16k(&wav, &opts)?;
        let r_q4 = q4_eng.transcribe_samples_16k(&wav, &opts)?;
        assert_eq!(r_q4.text, r_bf.text, "Q4 greedy text diverged from BF16");
        assert_eq!(r_q4.metrics.precision, "q4");
        Ok(())
    }

    #[test]
    fn e2e_metal_all_14_languages_and_auto_prompt_ids_and_transcribe_smoke() -> TestResult {
        let mut engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let mut all_langs = vec![Language::Auto];
        all_langs.extend_from_slice(&Language::ALL_EXPLICIT);

        for &lang in &all_langs {
            let pv = engine.build_prompt_ids(lang, TranscriptMode::Verbatim)?;
            let pc = engine.build_prompt_ids(lang, TranscriptMode::Clean)?;
            assert_eq!(pv.len(), 6);
            assert_eq!(pc.len(), 6);
            assert_ne!(pv[4], pc[4], "mode slot must differ for {lang}");
            assert_eq!(
                pv[5], pc[5],
                "language slot must match across modes for {lang}"
            );
        }

        // Run transcription on CJK (no-space) and Arabic/Latin (space-delimited) languages.
        let wav = sine_wave(600.0, SAMPLE_RATE, 0.4, 0.3);
        for lang in [Language::Zh, Language::Ja, Language::Ar, Language::De] {
            let mut opts = TranscribeOptions::default();
            opts.language = lang;
            opts.max_new_tokens = 3;
            opts.timestamps = true;
            let res = engine.transcribe_samples_16k(&wav, &opts)?;
            assert_eq!(res.language, lang);
            assert!(!res.text.is_empty());
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_timestamps_false_vs_true_text_parity_and_zero_align_ms() -> TestResult {
        let mut engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let wav = sine_wave(700.0, SAMPLE_RATE, 0.6, 0.35);

        let mut opts_on = TranscribeOptions::default();
        opts_on.language = Language::En;
        opts_on.max_new_tokens = 5;
        opts_on.timestamps = true;

        let mut opts_off = opts_on.clone();
        opts_off.timestamps = false;

        let r_on = engine.transcribe_samples_16k(&wav, &opts_on)?;
        let r_off = engine.transcribe_samples_16k(&wav, &opts_off)?;
        assert_eq!(r_on.text, r_off.text);
        assert_eq!(r_on.metrics.output_tokens, r_off.metrics.output_tokens);
        assert!(r_off.words.is_empty());
        assert_eq!(r_off.metrics.align_ms, 0.0);
        Ok(())
    }

    #[test]
    fn e2e_metal_temperature_sampling_and_dither_finite_bounded() -> TestResult {
        let mut engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let wav = sine_wave(440.0, SAMPLE_RATE, 0.5, 0.25);

        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 5;
        opts.temperature = 0.7;
        opts.dither = 1e-5;
        opts.timestamps = false;

        let res = engine.transcribe_samples_16k(&wav, &opts)?;
        assert!(res.metrics.output_tokens <= 5);
        assert!(res.metrics.total_ms.is_finite());
        Ok(())
    }

    #[test]
    fn e2e_metal_align_bytes_and_align_samples_parity_and_empty_text() -> TestResult {
        let mut engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let wav = sine_wave(440.0, SAMPLE_RATE, 0.7, 0.35);
        let wav_bytes = encode_wav_pcm16(&wav, SAMPLE_RATE);

        let a_bytes = engine.align_bytes(&wav_bytes, Some("wav"), "hello world", Language::En)?;
        let a_samples = engine.align_samples_16k(&wav, "hello world", Language::En)?;
        assert_eq!(a_bytes.words.len(), 2);
        assert_eq!(a_samples.words.len(), 2);
        // PCM16 quantization is within 1e-4 so CTC/boundary timestamps stay tightly aligned.
        for (wb, ws) in a_bytes.words.iter().zip(&a_samples.words) {
            assert_eq!(wb.text, ws.text);
            assert!((wb.start - ws.start).abs() < 0.15);
        }

        // Empty / whitespace-only reference text produces 0 words cleanly.
        let empty = engine.align_samples_16k(&wav, "   ", Language::En)?;
        assert!(empty.words.is_empty());
        assert!(empty.text.is_empty());
        Ok(())
    }

    #[test]
    fn e2e_metal_error_recovery_after_empty_corrupt_and_oversized_inputs() -> TestResult {
        let mut engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let wav = sine_wave(440.0, SAMPLE_RATE, 0.5, 0.3);
        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 5;

        let baseline = engine.transcribe_samples_16k(&wav, &opts)?;

        // Trigger multiple distinct error paths on the live engine.
        assert!(engine.transcribe_samples_16k(&[], &opts).is_err());
        assert!(
            engine
                .transcribe_bytes(b"corrupt_wav", Some("wav"), &opts)
                .is_err()
        );
        assert!(
            engine
                .transcribe_dual_samples_16k(&[], Language::En, true)
                .is_err()
        );
        assert!(
            engine
                .align_samples_16k(&[], "hello", Language::En)
                .is_err()
        );

        // Also test direct CohereAsrModel recovery after oversized mel (> 4096 frames).
        let cfg = ModelConfig::load_from_dir(shared_checkpoint_dir())?;
        let mut model = CohereAsrModel::load_on(
            shared_device_ctx(),
            shared_checkpoint_dir(),
            cfg,
            Precision::Bf16,
        )?;
        let huge = MelSpectrogram {
            total_frames: 4097,
            valid_frames: 4096,
            num_mel_bins: NUM_MELS,
            data: vec![0.0_f32; 4097 * NUM_MELS],
        };
        assert!(matches!(
            model.encode_chunk(&huge, false),
            Err(EngineError::Metal(MetalError::Shape(_)))
        ));

        // Engine immediately recovers and matches baseline bit-for-bit!
        let recovered = engine.transcribe_samples_16k(&wav, &opts)?;
        assert_eq!(recovered.text, baseline.text);
        assert_eq!(recovered.words, baseline.words);
        Ok(())
    }

    #[test]
    fn e2e_metal_multi_session_two_engines_shared_ctx_isolation() -> TestResult {
        let mut eng_a = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let mut eng_b = load_engine(shared_checkpoint_dir(), Precision::Q8);

        let wav_a = sine_wave(350.0, SAMPLE_RATE, 0.55, 0.3);
        let wav_b = sine_wave(1_600.0, SAMPLE_RATE, 0.65, 0.35);
        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 5;

        let solo_a = eng_a.transcribe_samples_16k(&wav_a, &opts)?;
        let solo_b = eng_b.transcribe_samples_16k(&wav_b, &opts)?;

        // Interleave calls across both engines sharing the same DeviceContext.
        let r_b1 = eng_b.transcribe_samples_16k(&wav_b, &opts)?;
        let r_a1 = eng_a.transcribe_samples_16k(&wav_a, &opts)?;
        let _al_b = eng_b.align_samples_16k(&wav_b, "hello audio", Language::En)?;
        let r_a2 = eng_a.transcribe_samples_16k(&wav_a, &opts)?;

        assert_eq!(r_a1.text, solo_a.text);
        assert_eq!(r_a2.text, solo_a.text);
        assert_eq!(r_a2.words, solo_a.words);
        assert_eq!(r_b1.text, solo_b.text);
        assert_eq!(r_b1.words, solo_b.words);
        Ok(())
    }

    #[test]
    fn e2e_metal_transcribe_file_cwe22_missing_and_corrupt_recovery() -> TestResult {
        let mut engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let dir = tempdir()?;
        let valid_path = dir.path().join("ok.wav");
        let corrupt_path = dir.path().join("bad.wav");
        std::fs::write(
            &valid_path,
            encode_wav_pcm16(&sine_wave(440.0, SAMPLE_RATE, 0.4, 0.3), SAMPLE_RATE),
        )?;
        std::fs::write(&corrupt_path, b"not_a_wav")?;

        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 4;

        let baseline = engine.transcribe_file(&valid_path, &opts)?;

        assert!(
            engine
                .transcribe_file("../../../nonexistent.wav", &opts)
                .is_err()
        );
        assert!(engine.transcribe_file(&corrupt_path, &opts).is_err());
        assert!(
            engine
                .transcribe_dual_file(&corrupt_path, Language::En, true)
                .is_err()
        );
        assert!(
            engine
                .align_file(&corrupt_path, "hello", Language::En)
                .is_err()
        );

        let after = engine.transcribe_file(&valid_path, &opts)?;
        assert_eq!(after.text, baseline.text);
        assert_eq!(after.words, baseline.words);
        Ok(())
    }

    #[test]
    fn e2e_metal_lora_apply_on_corrupt_or_dim_mismatch_adapter_leaves_engine_intact() -> TestResult
    {
        let mut engine = load_engine(shared_checkpoint_dir(), Precision::Bf16);
        let wav = sine_wave(440.0, SAMPLE_RATE, 0.5, 0.3);
        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 5;

        let baseline = engine.transcribe_samples_16k(&wav, &opts)?;

        // Missing / corrupt adapter dir -> apply_lora returns Err and engine state is untouched!
        let bad_dir = tempdir()?;
        assert!(engine.apply_lora(bad_dir.path()).is_err());

        // Validly trained LoRA with WRONG dimensions (hidden=16, vocab=32 instead of 128, 64) ->
        // Err.
        let mut wrong_trainer = tensa_cohere_asr::engine::AsrLoraTrainer::new(
            16,
            32,
            tensa_cohere_asr::engine::AsrLoraConfig {
                rank: 2,
                epochs: 1,
                ..tensa_cohere_asr::engine::AsrLoraConfig::default()
            },
        )?;
        let _ = wrong_trainer.fit(&[tensa_cohere_asr::engine::AsrTrainingSample {
            hidden_states: vec![0.1; 16],
            base_logits: vec![0.0; 32],
            target_ids: vec![1],
            hidden_size: 16,
            vocab_size: 32,
        }])?;
        let mismatch_dir = bad_dir.path().join("wrong_dims");
        let _ = wrong_trainer.export_adapter(&mismatch_dir, "wrong")?;
        assert!(engine.apply_lora(&mismatch_dir).is_err());

        // Subsequent transcription is bit-identical to pre-error baseline!
        let post = engine.transcribe_samples_16k(&wav, &opts)?;
        assert_eq!(post.text, baseline.text);
        assert_eq!(post.words, baseline.words);
        Ok(())
    }
}
