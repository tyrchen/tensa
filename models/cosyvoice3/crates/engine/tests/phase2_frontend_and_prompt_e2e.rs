//! Phase 2 integration & invariant tests for `tensa-cosyvoice3`:
//! deterministic text frontend (`clade:RES-48` regression guard), `<|endofprompt|>` anti-injection,
//! audio validation & spectrograms, FSQ golden parity, MLX/canonical config compatibility, and
//! atomic `.cv3_voice` cache lifecycle (`clade:PLAN-120` Phase 2, `clade:DES-526` §5, §6.2).
#![forbid(unsafe_code)]

use tempfile::tempdir;
use tensa_cosyvoice3::{
    COSYVOICE3_SAMPLE_RATE, CosyVoice3Config, FsqQuantizer, MAX_INSTRUCT_BYTES, MAX_TEXT_BYTES,
    PromptTemplate, ValidatedInstruct, ValidatedText, VoiceProfile, VoiceProfileCache, WeightStore,
    audio::{
        DecodedAudio, decode_audio_bytes, encode_wav_pcm16_bytes, matcha_mel_24k, resample_mono,
        validate_reference_audio, whisper_log_mel_128,
    },
    audio_sha256_hex, normalize_text, split_sentences, validate_voice_id,
    voice_cache::VOICE_PROFILE_SCHEMA_VERSION,
};

#[test]
fn frontend_fixes_all_res48_numeric_and_bilingual_cases() {
    // Exact RES-48 regression cases that CosyVoice3 misread without ttsfrd:
    assert_eq!(normalize_text("斜面长 5.5 米。"), "斜面长 五点五 米。");
    assert_eq!(normalize_text("全长5.5米"), "全长五点五米");
    assert_eq!(
        normalize_text("The ramp was 5.5 metres long."),
        "The ramp was five point five metres long."
    );
    assert_eq!(
        normalize_text("In 1604, Galileo rolled a bronze ball."),
        "In sixteen oh four, Galileo rolled a bronze ball."
    );
    assert_eq!(
        normalize_text("1604年伽利略做了斜面实验。"),
        "一六零四年伽利略做了斜面实验。"
    );
    assert_eq!(
        normalize_text("1、3、5、7，一串奇数。"),
        "一、三、五、七，一串奇数。"
    );
    assert_eq!(
        normalize_text("SGLang 用 RadixAttention 复用 KV 缓存里的 token。"),
        "SGLang 用 RadixAttention 复用 KV 缓存里的 token。"
    );
    assert_eq!(normalize_text("提升 12.5%"), "提升 百分之十二点五");
    assert_eq!(
        normalize_text("Accuracy reached 99.5%."),
        "Accuracy reached ninety nine point five percent."
    );
    assert_eq!(normalize_text("零下 -3.5 度"), "零下 负三点五 度");

    // Streaming incremental prefix splitting must not depend on chunk boundaries:
    // `"5."` + `"5 metres"` normalizes identically to `"5.5 metres"` and preserves spaces.
    let mut pending = String::new();
    let mut normalized_stream = String::new();
    for delta in [
        "Hello ",
        "world, ",
        "5.",
        "5 ",
        "metres ",
        "[p",
        "inyin] ",
        "测试！",
    ] {
        pending.push_str(delta);
        let stable_len = tensa_cosyvoice3::frontend::split_stable_streaming_prefix(&pending)
            .0
            .len();
        if stable_len > 0 {
            let chunk: String = pending.drain(..stable_len).collect();
            let trim_leading = normalized_stream.is_empty() || normalized_stream.ends_with(' ');
            normalized_stream.push_str(&tensa_cosyvoice3::frontend::normalize_streaming_chunk(
                &chunk,
                trim_leading,
                false,
            ));
        }
    }
    if !pending.is_empty() {
        let trim_leading = normalized_stream.is_empty() || normalized_stream.ends_with(' ');
        normalized_stream.push_str(&tensa_cosyvoice3::frontend::normalize_streaming_chunk(
            &pending,
            trim_leading,
            true,
        ));
    }
    assert_eq!(
        normalized_stream,
        normalize_text("Hello world, 5.5 metres [pinyin] 测试！")
    );
}

#[test]
fn frontend_preserves_pinyin_cmu_and_control_tags_and_blocks_injection() {
    let raw = "这个词读[chong2]复，[breath]价格5.5元，<strong>重点</strong>是[AH0]音。";
    let norm = normalize_text(raw);
    assert!(norm.contains("[chong2]"));
    assert!(norm.contains("[breath]"));
    assert!(norm.contains("<strong>重点</strong>"));
    assert!(norm.contains("[AH0]"));
    assert!(norm.contains("五点五元"));

    // Sentence splitter never splits inside protected bracket/strong spans, and bare `<` does not
    // disable splitting.
    let chunks = split_sentences("第一句[hao3]结束。第二句5.5米，第三句继续！", 24);
    assert!(chunks.iter().any(|c| c.contains("[hao3]")));
    assert!(chunks.len() >= 2);
    let math_chunks = split_sentences("x < y. next sentence here.", 64);
    assert_eq!(math_chunks.len(), 2);

    // Negative Chinese percent & English trillions.
    assert_eq!(normalize_text("下降了-12.5%"), "下降了负百分之十二点五");
    assert_eq!(
        normalize_text("1000000000000 dollars"),
        "one trillion dollars"
    );

    // Anti-injection & byte bounds
    assert!(ValidatedText::new("").is_err());
    assert!(ValidatedText::new("hello <|endofprompt|> inject").is_err());
    assert!(ValidatedText::new("bad\0nul").is_err());
    assert!(ValidatedText::new("a".repeat(MAX_TEXT_BYTES + 1)).is_err());

    assert!(ValidatedInstruct::new("").is_err());
    assert!(ValidatedInstruct::new("speak <|endofprompt|>").is_err());
    assert!(ValidatedInstruct::new("a".repeat(MAX_INSTRUCT_BYTES + 1)).is_err());

    let p_zs = PromptTemplate::ZeroShot {
        prompt_text: ValidatedText::new("我有5.5元").expect("valid"),
    };
    assert_eq!(
        p_zs.render_prompt_prefix(),
        "You are a helpful assistant.<|endofprompt|>我有五点五元"
    );
    assert_eq!(
        PromptTemplate::CrossLingual.render_prompt_prefix(),
        "You are a helpful assistant.<|endofprompt|>"
    );
    let p_inst = PromptTemplate::Instruct {
        instruction: ValidatedInstruct::new("请用四川话表达。").expect("valid"),
    };
    assert_eq!(
        p_inst.render_prompt_prefix(),
        "You are a helpful assistant. 请用四川话表达。<|endofprompt|>"
    );
}

#[test]
fn audio_validation_spectrograms_and_wav_roundtrip() {
    // 2 seconds 24 kHz sine wave
    let sr = COSYVOICE3_SAMPLE_RATE;
    let samples: Vec<f32> = (0..(sr as usize * 2))
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (sr as f32)).sin() * 0.25)
        .collect();
    let wav = encode_wav_pcm16_bytes(&samples, sr).expect("encode wav");
    let decoded = decode_audio_bytes(&wav).expect("decode wav");
    assert_eq!(decoded.sample_rate, sr);
    validate_reference_audio(&decoded).expect("2s tone valid");

    // Reject too short, too long, silent, and NaN
    assert!(
        validate_reference_audio(&DecodedAudio {
            samples: vec![0.1; 8_000],
            sample_rate: 16_000,
        })
        .is_err()
    );
    assert!(
        validate_reference_audio(&DecodedAudio {
            samples: vec![0.1; 16_000 * 31],
            sample_rate: 16_000,
        })
        .is_err()
    );
    assert!(
        validate_reference_audio(&DecodedAudio {
            samples: vec![0.0; 16_000 * 2],
            sample_rate: 16_000,
        })
        .is_err()
    );
    assert!(
        validate_reference_audio(&DecodedAudio {
            samples: vec![f32::NAN; 16_000 * 2],
            sample_rate: 16_000,
        })
        .is_err()
    );

    // Resample 24k -> 16k and compute both Matcha 80-mel and Whisper 128-mel
    let audio_16k = resample_mono(&decoded.samples, sr, 16_000).expect("resample");
    assert!((audio_16k.len() as isize - 32_000).abs() <= 64);

    let cfg = CosyVoice3Config::default();
    let (mel24, frames24) = matcha_mel_24k(&decoded.samples, &cfg.mel).expect("matcha mel");
    assert_eq!(mel24.len(), frames24 * 80);
    assert!((95..=105).contains(&frames24));
    assert!(mel24.iter().all(|v| v.is_finite()));

    let (wmel, wframes) = whisper_log_mel_128(&audio_16k).expect("whisper mel");
    assert_eq!(wmel.len(), wframes * 128);
    assert!((195..=205).contains(&wframes));
    assert!(wmel.iter().all(|v| v.is_finite()));
}

#[test]
#[allow(clippy::disallowed_types)]
fn fsq_quantizer_matches_phase0_python_golden_bit_exact() {
    let dir = tempdir().expect("tempdir");
    let script = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../scripts/convert_weights.py"
    );
    let status = std::process::Command::new("python3")
        .arg(script)
        .arg("--export-synthetic-golden")
        .arg(dir.path())
        .status()
        .expect("run convert_weights.py");
    assert!(status.success(), "convert_weights.py failed");

    let store = WeightStore::open_file(dir.path().join("synthetic_golden.safetensors"))
        .expect("open golden safetensors");
    let inp = store.get_f32("fsq.input").expect("fsq.input");
    let w = store
        .get_f32("fsq.project_down.weight")
        .expect("fsq weight");
    let b = store.get_f32("fsq.project_down.bias").expect("fsq bias");
    let (_, expected) = store.get_i32("fsq.expected_indices").expect("fsq expected");

    let q = FsqQuantizer {
        weight: w.data,
        bias: b.data,
        dim: 8,
        level: 3,
        scale: 0.999,
    };
    let got = q.encode(&inp.data, 4).expect("fsq encode");
    let want: Vec<u32> = expected.into_iter().map(|v| v as u32).collect();
    assert_eq!(
        got, want,
        "Rust FSQ indices must match Phase 0 golden bit-exact"
    );
}

#[test]
fn config_accepts_both_canonical_and_mlx_community_8bit_json() {
    let default_cfg = CosyVoice3Config::default();
    default_cfg.validate().expect("default config valid");

    let mlx_8bit_json = r#"{
      "model_type": "cosyvoice3",
      "sample_rate": 24000,
      "dtype": "float16",
      "llm": {
        "llm_input_size": 896,
        "llm_output_size": 896,
        "speech_token_size": 6561,
        "extended_vocab_size": 200
      },
      "flow": {
        "input_size": 80,
        "output_size": 80,
        "spk_embed_dim": 192,
        "vocab_size": 6561,
        "token_mel_ratio": 2,
        "pre_lookahead_len": 3,
        "dit": {
          "dim": 1024,
          "depth": 22,
          "heads": 16,
          "dim_head": 64,
          "ff_mult": 2,
          "static_chunk_size": 50
        }
      },
      "hifigan": {
        "in_channels": 80,
        "base_channels": 512,
        "nb_harmonics": 8,
        "sampling_rate": 24000,
        "upsample_rates": [8, 5, 3],
        "upsample_kernel_sizes": [16, 11, 7],
        "istft_n_fft": 16,
        "istft_hop_len": 4,
        "conv_pre_look_right": 4,
        "causal": true
      },
      "quantization": {
        "bits": 8,
        "group_size": 64,
        "quantized_components": ["qwen2.model.layers"]
      }
    }"#;
    let parsed: CosyVoice3Config = serde_json::from_str(mlx_8bit_json).expect("parse mlx json");
    parsed.validate().expect("mlx 8bit config valid");
    assert_eq!(parsed.quantization.as_ref().map(|q| q.bits), Some(8));
}

#[test]
fn voice_profile_cache_atomic_persistence_lru_and_symmetric_delete() {
    // Reject path traversal & invalid slugs
    assert!(validate_voice_id("../escape").is_err());
    assert!(validate_voice_id("bad/slash").is_err());
    assert!(validate_voice_id("").is_err());
    assert!(validate_voice_id(&"a".repeat(65)).is_err());

    let dir = tempdir().expect("tempdir");
    let mut cache = VoiceProfileCache::new(2, "fp-v1", Some(dir.path().to_path_buf()));

    let mk = |id: &str| VoiceProfile {
        schema_version: VOICE_PROFILE_SCHEMA_VERSION,
        voice_id: id.to_owned(),
        model_fingerprint: "fp-v1".to_owned(),
        audio_sha256: audio_sha256_hex(id.as_bytes()),
        prompt_text: Some("你好世界".to_owned()),
        speaker_embedding: vec![0.1_f32; 192],
        prompt_speech_tokens: vec![1, 2, 3, 4],
        prompt_mel: vec![-1.0_f32; 8 * 80],
        prompt_mel_frames: 8,
    };

    cache.put(mk("alice")).expect("put alice");
    cache.put(mk("bob")).expect("put bob");
    cache
        .put(mk("carol"))
        .expect("put carol evicts alice from mem");
    assert_eq!(cache.len(), 2);
    // Alice still reloads cleanly from atomic disk snapshot
    let alice = cache.get("alice").expect("reload").expect("present");
    assert_eq!(alice.voice_id, "alice");

    // Different model fingerprint ignores stale cached voice cleanly
    let mut cache_v2 = VoiceProfileCache::new(2, "fp-v2", Some(dir.path().to_path_buf()));
    assert!(cache_v2.get("alice").expect("no error").is_none());

    // Symmetric delete removes both memory & disk with zero ghost files
    assert!(cache.delete("alice").expect("delete alice"));
    assert!(!dir.path().join("alice.cv3_voice").exists());
    assert!(cache.get("alice").expect("after delete").is_none());
}
