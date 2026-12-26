//! End-to-end orthogonal test suite for `cohere-transcribe` (Cohere Transcribe 2.0 ASR,
//! Domain D18 of `clade:VP-50`).
//!
//! Covers:
//! - Audio preprocessing: multi-rate resampling (8k/24k/44.1k/48k -> 16k), stereo-to-mono downmix,
//!   PCM16/F32 WAV decoding, corrupt/truncated/empty/sr=0 rejection, log-mel spectrogram
//!   invariants, energy-based long-audio chunking.
//! - Configuration, language/mode/precision parsing, CTC forced alignment, word-boundary DP
//!   fallback, CJK normalization, verbatim/clean filler diffing, SRT/VTT subtitle formatting, and
//!   LM-Head LoRA training + BLAKE3 tamper verification.
//! - Synthetic tiny FastConformer + GQA Decoder + Alignment Heads + Metal runtime kernel parity
//!   (gated cleanly under `#[cfg(all(target_os = "macos", not(feature = "cuda")))]`).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{f64::consts::PI, io::Cursor, str::FromStr};

use hound::{SampleFormat, WavSpec, WavWriter};
use tempfile::tempdir;
use tensa_cohere_asr::{
    core::{
        AlignmentParams,
        align::{log_softmax_rows, normalize_for_alignment},
        align_words_single_chunk, ctc_forced_align, decode_audio_bytes, decode_audio_file,
        diff_verbatim_clean, extract_filler_spans, extract_log_mel, is_cjk_or_kana_char,
        is_cjk_or_kana_script, merge_ctc_tokens, place_word_boundaries, resample_to_16k,
        slaney_mel_filter_bank, split_audio_chunks_energy,
    },
    engine::{
        AsrLoraConfig, AsrLoraTrainer, AsrTrainingSample, CoreError, DiffKind, EngineConfig,
        EngineError, FULL_MODEL, Language, MelConfig, ModelConfig, NANO_MODEL, Precision,
        SAMPLE_RATE, TranscribeEngine, TranscribeOptions, TranscriptMode, WordTimestamp,
        format_srt, format_vtt, load_asr_lora_adapter,
    },
};

// ---------------------------------------------------------------------------
// Cross-platform helpers
// ---------------------------------------------------------------------------

fn sine_wave(freq_hz: f64, sample_rate: u32, duration_s: f64, amplitude: f32) -> Vec<f32> {
    let n = (duration_s * f64::from(sample_rate)).round() as usize;
    (0..n)
        .map(|i| {
            let t = (i as f64) / f64::from(sample_rate);
            ((2.0 * PI * freq_hz * t).sin() as f32) * amplitude
        })
        .collect()
}

fn encode_wav_pcm16(samples: &[f32], channels: u16, sample_rate: u32) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    {
        let mut writer =
            WavWriter::new(&mut cursor, spec).unwrap_or_else(|e| panic!("WavWriter failed: {e}"));
        for &s in samples {
            let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
            writer
                .write_sample(q)
                .unwrap_or_else(|e| panic!("write_sample failed: {e}"));
        }
        writer
            .finalize()
            .unwrap_or_else(|e| panic!("finalize wav failed: {e}"));
    }
    cursor.into_inner()
}

fn encode_wav_f32(samples: &[f32], channels: u16, sample_rate: u32) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    {
        let mut writer =
            WavWriter::new(&mut cursor, spec).unwrap_or_else(|e| panic!("WavWriter failed: {e}"));
        for &s in samples {
            writer
                .write_sample(s)
                .unwrap_or_else(|e| panic!("write_sample failed: {e}"));
        }
        writer
            .finalize()
            .unwrap_or_else(|e| panic!("finalize wav failed: {e}"));
    }
    cursor.into_inner()
}

/// Computes single-frequency DFT magnitude normalized by sample count (Goertzel-like probe).
fn dft_magnitude_at(samples: &[f32], sample_rate: u32, freq_hz: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    let omega = 2.0 * PI * freq_hz / f64::from(sample_rate);
    for (i, &s) in samples.iter().enumerate() {
        let phase = omega * (i as f64);
        re += f64::from(s) * phase.cos();
        im -= f64::from(s) * phase.sin();
    }
    (re * re + im * im).sqrt() / (samples.len() as f64)
}

fn build_minimal_word_tokenizer_json(
    vocab: &[(&str, u32)],
    special_tokens: &[(&str, u32)],
) -> String {
    let mut vocab_map = serde_json::Map::new();
    for &(tok, id) in vocab {
        vocab_map.insert(tok.to_owned(), serde_json::Value::from(id));
    }
    for &(tok, id) in special_tokens {
        vocab_map.insert(tok.to_owned(), serde_json::Value::from(id));
    }
    let added: Vec<serde_json::Value> = special_tokens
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
            "vocab": vocab_map,
            "unk_token": "<unk>"
        }
    })
    .to_string()
}

// ---------------------------------------------------------------------------
// A. Audio Preprocessing, WAV Decoding & Resampling (Tests 1-8)
// ---------------------------------------------------------------------------

#[test]
fn e2e_resample_to_16k_preserves_duration_and_frequency_across_standard_rates() {
    for &src_rate in &[8_000_u32, 24_000, 44_100, 48_000] {
        let input = sine_wave(440.0, src_rate, 0.25, 0.5);
        let out = resample_to_16k(&input, src_rate);
        let expected_len =
            ((input.len() as f64) * f64::from(SAMPLE_RATE) / f64::from(src_rate)).round() as usize;
        assert_eq!(out.len(), expected_len, "length mismatch for sr={src_rate}");
        assert!(
            out.iter().all(|v| v.is_finite()),
            "non-finite sample for sr={src_rate}"
        );

        let peak_440 = dft_magnitude_at(&out, SAMPLE_RATE, 440.0);
        let off_1500 = dft_magnitude_at(&out, SAMPLE_RATE, 1500.0);
        assert!(
            peak_440 > 0.20,
            "440 Hz tone lost at sr={src_rate}: mag={peak_440}"
        );
        assert!(
            peak_440 > off_1500 * 15.0,
            "spectral leakage at sr={src_rate}: peak={peak_440} off={off_1500}"
        );
    }
}

#[test]
fn e2e_resample_to_16k_identity_empty_and_antialiasing() {
    let empty = resample_to_16k(&[], 48_000);
    assert!(empty.is_empty());

    let orig = sine_wave(600.0, SAMPLE_RATE, 0.1, 0.4);
    let same = resample_to_16k(&orig, SAMPLE_RATE);
    assert_eq!(same, orig);

    // 12 kHz tone sampled at 48 kHz exceeds 16 kHz Nyquist (8 kHz) -> Lanczos low-pass suppresses
    // it.
    let hf = sine_wave(12_000.0, 48_000, 0.25, 0.8);
    let down = resample_to_16k(&hf, 48_000);
    // Measure interior (skip 32 boundary samples for filter warm-up).
    let interior = &down[32..down.len() - 32];
    let rms = (interior
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / interior.len() as f64)
        .sqrt();
    assert!(
        rms < 0.05,
        "12 kHz tone aliased into 16 kHz band: rms={rms}"
    );
}

#[test]
fn e2e_decode_audio_bytes_pcm16_and_f32_wav_roundtrip() {
    let tone_16k = sine_wave(500.0, 16_000, 0.2, 0.5);
    let pcm16_wav = encode_wav_pcm16(&tone_16k, 1, 16_000);
    let dec_pcm16 = decode_audio_bytes(&pcm16_wav, Some("wav"))
        .unwrap_or_else(|e| panic!("pcm16 decode failed: {e}"));
    assert_eq!(dec_pcm16.len(), tone_16k.len());
    for (a, b) in tone_16k.iter().zip(&dec_pcm16) {
        assert!((a - b).abs() < 5e-4, "pcm16 mismatch: {a} vs {b}");
    }

    let tone_48k = sine_wave(500.0, 48_000, 0.2, 0.4);
    let f32_wav = encode_wav_f32(&tone_48k, 1, 48_000);
    let dec_f32 = decode_audio_bytes(&f32_wav, Some("wav"))
        .unwrap_or_else(|e| panic!("f32 decode failed: {e}"));
    assert_eq!(dec_f32.len(), 3_200);
    assert!(dft_magnitude_at(&dec_f32, SAMPLE_RATE, 500.0) > 0.15);
}

#[test]
fn e2e_decode_audio_bytes_stereo_to_mono_downmix() {
    // Interleaved stereo: L = +0.6, R = -0.2 -> mono mean = +0.2.
    let frames = 1600_usize;
    let mut stereo = Vec::with_capacity(frames * 2);
    for _ in 0..frames {
        stereo.push(0.6_f32);
        stereo.push(-0.2_f32);
    }
    let wav = encode_wav_f32(&stereo, 2, 16_000);
    let mono = decode_audio_bytes(&wav, Some("wav"))
        .unwrap_or_else(|e| panic!("stereo decode failed: {e}"));
    assert_eq!(mono.len(), frames);
    for &v in &mono {
        assert!((v - 0.2).abs() < 1e-5, "expected 0.2, got {v}");
    }

    // Exact anti-phase stereo cancels to ~0.0.
    let tone = sine_wave(440.0, 16_000, 0.1, 0.5);
    let mut anti = Vec::with_capacity(tone.len() * 2);
    for &s in &tone {
        anti.push(s);
        anti.push(-s);
    }
    let anti_wav = encode_wav_f32(&anti, 2, 16_000);
    let anti_mono = decode_audio_bytes(&anti_wav, Some("wav"))
        .unwrap_or_else(|e| panic!("anti-phase decode failed: {e}"));
    assert!(anti_mono.iter().all(|&v| v.abs() < 1e-6));
}

#[test]
fn e2e_decode_audio_bytes_rejects_corrupt_truncated_empty_and_invalid_codec_wav() {
    // 1. Empty payload.
    assert!(matches!(
        decode_audio_bytes(&[], Some("wav")),
        Err(CoreError::AudioDecode(_))
    ));

    // 2. Random garbage bytes.
    assert!(matches!(
        decode_audio_bytes(b"NOT_A_VALID_AUDIO_STREAM_0123456789", Some("wav")),
        Err(CoreError::AudioDecode(_))
    ));

    // 3. Truncated RIFF/WAV header.
    let valid_wav = encode_wav_pcm16(&[0.1; 160], 1, 16_000);
    assert!(matches!(
        decode_audio_bytes(&valid_wav[..18], Some("wav")),
        Err(CoreError::AudioDecode(_))
    ));

    // 4. Valid WAV container with 0 sample frames.
    let empty_wav = encode_wav_pcm16(&[], 1, 16_000);
    assert!(matches!(
        decode_audio_bytes(&empty_wav, Some("wav")),
        Err(CoreError::AudioDecode(_))
    ));

    // 5. WAV header with unsupported audio format tag (0xFFFF at bytes 20..22).
    // Note: sample_rate=0 in WAV fmt chunk currently triggers an unguarded panic in symphonia-core
    // (`TimeBase cannot have 0 numerator or denominator`), reported separately as a production bug.
    let mut bad_fmt_wav = valid_wav;
    bad_fmt_wav[20..22].copy_from_slice(&0xFFFF_u16.to_le_bytes());
    assert!(matches!(
        decode_audio_bytes(&bad_fmt_wav, Some("wav")),
        Err(CoreError::AudioDecode(_))
    ));
}

#[test]
fn e2e_decode_audio_file_reads_wav_and_rejects_missing_path() {
    let dir = tempdir().unwrap_or_else(|e| panic!("tempdir failed: {e}"));
    let wav_path = dir.path().join("tone.wav");
    let tone = sine_wave(880.0, 16_000, 0.15, 0.3);
    std::fs::write(&wav_path, encode_wav_pcm16(&tone, 1, 16_000))
        .unwrap_or_else(|e| panic!("write wav failed: {e}"));

    let decoded =
        decode_audio_file(&wav_path).unwrap_or_else(|e| panic!("decode_audio_file failed: {e}"));
    assert_eq!(decoded.len(), tone.len());

    let missing = dir.path().join("does_not_exist.wav");
    assert!(matches!(decode_audio_file(&missing), Err(CoreError::Io(_))));
}

#[test]
fn e2e_log_mel_shape_silence_floor_harmonic_peak_ordering_and_determinism() {
    let cfg = MelConfig::default();

    // 1. Silence: finite values, exact shape, trailing frame masked to 0.
    let silence = vec![0.0_f32; 16_000];
    let mel_sil =
        extract_log_mel(&silence, &cfg, 0.0).unwrap_or_else(|e| panic!("silence mel: {e}"));
    assert_eq!(mel_sil.total_frames, 101);
    assert_eq!(mel_sil.valid_frames, 100);
    assert_eq!(mel_sil.num_mel_bins, 128);
    assert_eq!(mel_sil.data.len(), 101 * 128);
    assert!(mel_sil.data.iter().all(|v| v.is_finite()));
    assert!(mel_sil.data[100 * 128..].iter().all(|&v| v == 0.0));

    // 2. Frequency ordering via Slaney filterbank peaks: 2500 Hz peaks in a strictly higher mel
    // bin than 440 Hz.
    let bank = slaney_mel_filter_bank(257, 128, 0.0, 8000.0, 16_000);
    let bin_440 = (440.0_f64 / 8000.0 * 256.0).round() as usize;
    let bin_2500 = (2500.0_f64 / 8000.0 * 256.0).round() as usize;
    let peak_mel_for_fft_bin = |fft_bin: usize| -> usize {
        (0..128)
            .max_by(|&a, &b| bank[a * 257 + fft_bin].total_cmp(&bank[b * 257 + fft_bin]))
            .unwrap_or(0)
    };
    let m_low = peak_mel_for_fft_bin(bin_440);
    let m_high = peak_mel_for_fft_bin(bin_2500);
    assert!(
        m_high > m_low + 20,
        "expected 2500 Hz mel bin ({m_high}) >> 440 Hz mel bin ({m_low})"
    );

    // 3. Determinism: repeated calls with dither=0.0 AND dither=1e-5 are bit-identical,
    // and non-zero dither perturbs pure silence away from zero variance.
    let tone = sine_wave(440.0, 16_000, 0.5, 0.3);
    let a = extract_log_mel(&tone, &cfg, 0.0).unwrap_or_else(|e| panic!("{e}"));
    let b = extract_log_mel(&tone, &cfg, 0.0).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(a.data, b.data);

    let d1 = extract_log_mel(&silence, &cfg, 1e-5).unwrap_or_else(|e| panic!("{e}"));
    let d2 = extract_log_mel(&silence, &cfg, 1e-5).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(d1.data, d2.data);
    assert_ne!(d1.data, mel_sil.data);
}

#[test]
fn e2e_log_mel_rejects_empty_and_energy_chunking_handles_boundaries() {
    let cfg = MelConfig::default();
    assert!(matches!(
        extract_log_mel(&[], &cfg, 0.0),
        Err(CoreError::InvalidArg(_))
    ));

    // Exact 35 s boundary stays a single chunk.
    let exact_35s = vec![0.1_f32; 35 * 16_000];
    let c35 = split_audio_chunks_energy(&exact_35s, &cfg);
    assert_eq!(c35.len(), 1);
    assert_eq!(c35[0].start_sample, 0);
    assert_eq!(c35[0].end_sample, exact_35s.len());
    assert!((c35[0].duration_s() - 35.0).abs() < 1e-6);

    // 75 s clip with quiet pauses at 32..33 s and 64..65 s -> 3 contiguous chunks, zero lost
    // samples.
    let mut long = vec![0.4_f32; 75 * 16_000];
    long[32 * 16_000..33 * 16_000].fill(0.0);
    long[64 * 16_000..65 * 16_000].fill(0.0);
    let chunks = split_audio_chunks_energy(&long, &cfg);
    assert_eq!(chunks.len(), 3);
    assert!(chunks[0].end_sample >= 32 * 16_000 && chunks[0].end_sample <= 33 * 16_000);
    assert!(chunks[1].end_sample >= 64 * 16_000 && chunks[1].end_sample <= 65 * 16_000);

    let mut reconstructed = Vec::with_capacity(long.len());
    for (idx, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.index, idx);
        assert_eq!(chunk.start_sample, reconstructed.len());
        assert!((chunk.start_s() - chunk.start_sample as f64 / 16_000.0).abs() < 1e-9);
        reconstructed.extend_from_slice(&chunk.samples);
        assert_eq!(chunk.end_sample, reconstructed.len());
    }
    assert_eq!(reconstructed, long);
}

// ---------------------------------------------------------------------------
// B. Config, Options, Alignment, Diff, Subtitles & LoRA (Tests 9-20)
// ---------------------------------------------------------------------------

#[test]
fn e2e_language_transcript_mode_and_precision_parsing_and_rejection() {
    assert_eq!(Language::ALL_EXPLICIT.len(), 14);
    for lang in Language::ALL_EXPLICIT {
        let parsed = Language::from_str(lang.as_str())
            .unwrap_or_else(|e| panic!("failed parsing {lang}: {e}"));
        assert_eq!(parsed, lang);
        assert_eq!(
            lang.is_no_space(),
            matches!(lang, Language::Zh | Language::Ja)
        );
    }
    assert_eq!(Language::from_str("").ok(), Some(Language::Auto));
    assert_eq!(Language::from_str("unklang").ok(), Some(Language::Auto));
    assert_eq!(Language::from_str("ZH-CN").ok(), Some(Language::Zh));
    assert_eq!(Language::Auto.prompt_code(), "unklang");
    assert!(matches!(
        Language::from_str("klingon"),
        Err(CoreError::InvalidArg(_))
    ));

    assert_eq!(
        TranscriptMode::from_str("VERBATIM").ok(),
        Some(TranscriptMode::Verbatim)
    );
    assert_eq!(
        TranscriptMode::from_str("clean").ok(),
        Some(TranscriptMode::Clean)
    );
    assert!(matches!(
        TranscriptMode::from_str("raw"),
        Err(CoreError::InvalidArg(_))
    ));

    assert_eq!(Precision::from_str("native").ok(), Some(Precision::Bf16));
    assert_eq!(Precision::from_str("int8").ok(), Some(Precision::Q8));
    assert_eq!(Precision::from_str("4bit").ok(), Some(Precision::Q4));
    assert!(matches!(
        Precision::from_str("fp8"),
        Err(CoreError::InvalidArg(_))
    ));
}

#[test]
fn e2e_transcribe_options_defaults_and_serde_roundtrip() {
    let def = TranscribeOptions::default();
    assert_eq!(def.language, Language::Auto);
    assert_eq!(def.mode, TranscriptMode::Verbatim);
    assert!(def.timestamps);
    assert_eq!(def.max_new_tokens, 512);
    assert!((def.temperature - 0.0).abs() < 1e-6);
    assert!((def.dither - 0.0).abs() < 1e-6);

    let mut custom = def;
    custom.language = Language::Ja;
    custom.mode = TranscriptMode::Clean;
    custom.timestamps = false;
    custom.max_new_tokens = 128;
    custom.temperature = 0.25;
    let json = serde_json::to_string(&custom).unwrap_or_else(|e| panic!("{e}"));
    let back: TranscribeOptions = serde_json::from_str(&json).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(back.language, Language::Ja);
    assert_eq!(back.mode, TranscriptMode::Clean);
    assert!(!back.timestamps);
    assert_eq!(back.max_new_tokens, 128);
    assert!((back.temperature - 0.25).abs() < 1e-6);

    assert_eq!(EngineConfig::default().with_model("nano").model, NANO_MODEL);
    assert_eq!(EngineConfig::default().with_model("2b").model, FULL_MODEL);
    assert_eq!(
        EngineConfig::default()
            .with_model("/tmp/local-asr")
            .with_precision(Precision::Q8)
            .with_progress(false)
            .precision,
        Precision::Q8
    );
}

#[test]
fn e2e_model_config_and_processor_params_loading_and_error_propagation() {
    let dir = tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    assert!(matches!(
        ModelConfig::load_from_dir(dir.path()),
        Err(EngineError::Io(_))
    ));

    // Corrupt JSON.
    std::fs::write(dir.path().join("config.json"), "{invalid_json")
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        ModelConfig::load_from_dir(dir.path()),
        Err(EngineError::Config(_))
    ));

    // Minimal valid config.json -> defaults populate cleanly.
    let minimal = serde_json::json!({
        "encoder_config": {
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 256
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 256
        },
        "alignment_head_config": {}
    });
    std::fs::write(dir.path().join("config.json"), minimal.to_string())
        .unwrap_or_else(|e| panic!("{e}"));
    let cfg = ModelConfig::load_from_dir(dir.path()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(cfg.encoder_config.head_dim(), 64);
    assert_eq!(cfg.decoder_config.num_key_value_heads, 4);
    assert_eq!(cfg.eos_token_id, 3);

    // Without processor_config.json -> defaults.
    let (mel_def, align_def) = cfg.load_processor_params(dir.path());
    assert_eq!(mel_def.num_mel_bins, 128);
    assert_eq!(align_def.word_boundary_window_frames, 48);

    // With processor_config.json -> overrides apply and hop_duration_s updates.
    let proc_cfg = serde_json::json!({
        "subsampling_factor": 4,
        "word_boundary_window_frames": 24,
        "word_boundary_penalty": 0.1,
        "word_boundary_min_duration_frames": 4,
        "feature_extractor": {
            "feature_size": 80,
            "sampling_rate": 16000,
            "hop_length": 320,
            "max_audio_clip_s": 20.0
        }
    });
    std::fs::write(
        dir.path().join("processor_config.json"),
        proc_cfg.to_string(),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let (mel_ov, align_ov) = cfg.load_processor_params(dir.path());
    assert_eq!(mel_ov.num_mel_bins, 80);
    assert_eq!(mel_ov.hop_length, 320);
    assert!((mel_ov.max_audio_clip_s - 20.0).abs() < 1e-6);
    assert_eq!(align_ov.subsampling_factor, 4);
    assert!((align_ov.hop_duration_s - 0.02).abs() < 1e-6);
}

#[test]
fn e2e_transcribe_engine_from_local_rejects_missing_or_corrupt_checkpoint() {
    let dir = tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let cfg = EngineConfig::default();

    // 1. Empty directory -> missing config.json (Io error).
    assert!(matches!(
        TranscribeEngine::from_local(dir.path(), cfg.clone()),
        Err(EngineError::Io(_))
    ));

    // 2. Valid config.json, missing tokenizer.json -> Tokenizer error.
    let minimal = serde_json::json!({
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
    });
    std::fs::write(dir.path().join("config.json"), minimal.to_string())
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        TranscribeEngine::from_local(dir.path(), cfg.clone()),
        Err(EngineError::Tokenizer(_))
    ));

    // 3. Corrupt tokenizer.json -> Tokenizer error.
    std::fs::write(dir.path().join("tokenizer.json"), "not json").unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        TranscribeEngine::from_local(dir.path(), cfg.clone()),
        Err(EngineError::Tokenizer(_))
    ));

    // 4. Valid tokenizer.json, missing alignment_tokenizer/tokenizer.json -> Tokenizer error.
    let tok = build_minimal_word_tokenizer_json(&[("hello", 1)], &[("<unk>", 0)]);
    std::fs::write(dir.path().join("tokenizer.json"), tok).unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        TranscribeEngine::from_local(dir.path(), cfg),
        Err(EngineError::Tokenizer(_))
    ));
}

#[test]
fn e2e_ctc_forced_align_infeasible_short_frames_and_repeat_blanks() {
    // Empty targets or zero frames -> None.
    assert!(ctc_forced_align(&[0.0; 8], 2, 4, &[], 0).is_none());
    assert!(ctc_forced_align(&[], 0, 4, &[1], 0).is_none());

    // Target [1, 1] needs at least 3 frames (1, blank, 1); 2 frames is infeasible.
    let lp2 = log_softmax_rows(&[0.0, 5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0], 2, 4);
    assert!(ctc_forced_align(&lp2, 2, 4, &[1, 1], 0).is_none());

    // Non-zero blank ID (blank = 3) with extreme logits checks numerical stability of log_softmax.
    let raw = [
        1000.0_f32, 990.0, 990.0, 995.0, // frame 0: token 0
        990.0, 990.0, 990.0, 1005.0, // frame 1: blank 3
        1000.0, 990.0, 990.0, 995.0, // frame 2: token 0
        990.0, 1002.0, 990.0, 995.0, // frame 3: token 1
    ];
    let lp = log_softmax_rows(&raw, 4, 4);
    assert!(lp.iter().all(|v| v.is_finite() && *v <= 1e-5));
    for row in lp.as_chunks::<4>().0 {
        let prob_sum: f32 = row.iter().map(|v| v.exp()).sum();
        assert!((prob_sum - 1.0).abs() < 1e-4, "row sum={prob_sum}");
    }
    let (labels, scores) =
        ctc_forced_align(&lp, 4, 4, &[0, 0, 1], 3).unwrap_or_else(|| panic!("expected valid path"));
    assert_eq!(labels, vec![0, 3, 0, 1]);
    let spans = merge_ctc_tokens(&labels, &scores, 3);
    assert_eq!(spans.len(), 3);
    assert_eq!(spans[0].token, 0);
    assert_eq!(spans[1].token, 0);
    assert_eq!(spans[2].token, 1);
}

#[test]
fn e2e_align_words_single_chunk_doubled_split_and_boundary_fallback() {
    // 2 encoder frames with 3 labels [1, 2, 1] -> triggers 2x frame split (4 frames >= 3)!
    let logits = [
        -2.0_f32, 4.0, 3.0, -2.0, // enc frame 0
        -2.0, 3.0, 4.0, -2.0, // enc frame 1
    ];
    let words = vec![
        ("alpha".to_owned(), vec![1]),
        ("beta".to_owned(), vec![2]),
        ("gamma".to_owned(), vec![1]),
    ];
    // Provide boundary logits with an infeasible min_duration (e.g., 20 frames for 3 words inside
    // 16 valid mel frames) to exercise graceful fallback to CTC times + alignment_warning.
    let boundary_logits = vec![0.0_f32; 16 * 2];
    let params = AlignmentParams {
        word_boundary_min_duration_frames: 20,
        ..AlignmentParams::default()
    };
    let (timed, warn) = align_words_single_chunk(
        &words,
        &logits,
        2,
        4,
        0,
        Some(&boundary_logits),
        16,
        32.5,
        params,
    );
    assert_eq!(timed.len(), 3);
    assert!(
        warn.as_deref()
            .is_some_and(|w| w.contains("infeasible word boundary")),
        "expected boundary fallback warning, got {warn:?}"
    );
    for w in &timed {
        assert!(w.start >= 32.5 && w.end >= w.start);
        assert!(w.score.is_some());
    }

    // Empty anchors on place_word_boundaries returns Some(vec![]).
    assert_eq!(
        place_word_boundaries(&[-1.0; 10], &[-1.0; 10], &[], 4, 0.05, 2),
        Some(Vec::new())
    );
}

#[test]
fn e2e_cjk_script_detection_and_unicode_alignment_normalization() {
    assert!(is_cjk_or_kana_char('汉'));
    assert!(is_cjk_or_kana_char('あ'));
    assert!(is_cjk_or_kana_char('カ'));
    assert!(!is_cjk_or_kana_char('A'));

    assert!(is_cjk_or_kana_script("你好世界啊 Rust")); // 5 CJK > 4 Latin
    assert!(!is_cjk_or_kana_script("你好世界 Rust")); // exact 4 vs 4 tie -> false
    assert!(is_cjk_or_kana_script("こんにちは東京"));
    assert!(!is_cjk_or_kana_script("Hello world 测试"));
    assert!(!is_cjk_or_kana_script("12345 !!!"));

    assert_eq!(normalize_for_alignment("Straße"), "strasse");
    assert_eq!(normalize_for_alignment("ＡＢＣ"), "abc");
    assert_eq!(normalize_for_alignment("Café"), "café");
}

#[test]
fn e2e_diff_verbatim_clean_handles_cjk_subword_timestamps_and_insertions() {
    // 1. Subword split ("M" + "ac") must not trigger false-positive filler removal when identical.
    let subwords = vec![
        WordTimestamp {
            text: "M".into(),
            start: 0.1,
            end: 0.2,
            score: None,
        },
        WordTimestamp {
            text: "ac".into(),
            start: 0.2,
            end: 0.4,
            score: None,
        },
        WordTimestamp {
            text: "works.".into(),
            start: 0.5,
            end: 0.9,
            score: None,
        },
    ];
    let same = diff_verbatim_clean(&subwords, "Mac works.", "Mac works.");
    assert!(same.iter().all(|s| s.kind == DiffKind::Keep));
    assert!(extract_filler_spans(&same, false).is_empty());
    assert_eq!(same[0].start, Some(0.1));
    assert_eq!(same[0].end, Some(0.4));

    // 2. CJK fillers concatenate without spaces when no_space=true.
    let zh_words = vec![
        WordTimestamp {
            text: "嗯".into(),
            start: 0.0,
            end: 0.2,
            score: None,
        },
        WordTimestamp {
            text: "那".into(),
            start: 0.2,
            end: 0.35,
            score: None,
        },
        WordTimestamp {
            text: "个".into(),
            start: 0.35,
            end: 0.5,
            score: None,
        },
        WordTimestamp {
            text: "好".into(),
            start: 0.6,
            end: 0.8,
            score: None,
        },
        WordTimestamp {
            text: "的".into(),
            start: 0.8,
            end: 1.0,
            score: None,
        },
    ];
    let zh_diff = diff_verbatim_clean(&zh_words, "嗯那个好的", "好的");
    let zh_fillers = extract_filler_spans(&zh_diff, true);
    assert_eq!(zh_fillers.len(), 1);
    assert_eq!(zh_fillers[0].text, "嗯那个");
    assert!((zh_fillers[0].start - 0.0).abs() < 1e-6);
    assert!((zh_fillers[0].end - 0.5).abs() < 1e-6);

    // 3. Replacement (Removed + Inserted) emits Inserted segment cleanly.
    let rep_diff = diff_verbatim_clean(&[], "gonna go", "going to go");
    assert!(rep_diff.iter().any(|s| s.kind == DiffKind::Inserted));
    assert!(rep_diff.iter().any(|s| s.kind == DiffKind::Removed));
}

#[test]
fn e2e_subtitle_srt_and_vtt_formatting_sentence_pause_and_cjk_wrapping() {
    assert_eq!(format_srt(&[], false), "");
    assert_eq!(format_vtt(&[], false), "WEBVTT\n\n");

    let words = vec![
        WordTimestamp {
            text: "Hello".into(),
            start: 0.5,
            end: 0.9,
            score: None,
        },
        WordTimestamp {
            text: "world.".into(),
            start: 0.95,
            end: 1.4,
            score: None,
        },
        WordTimestamp {
            text: "After".into(),
            start: 1.5,
            end: 1.8,
            score: None,
        },
        WordTimestamp {
            text: "pause".into(),
            start: 3661.25,
            end: 3662.0,
            score: None,
        },
    ];
    let srt = format_srt(&words, false);
    assert!(srt.contains("1\n00:00:00,500 --> 00:00:01,400\nHello world."));
    assert!(srt.contains("2\n00:00:01,500 --> 00:00:01,800\nAfter"));
    assert!(srt.contains("3\n01:01:01,250 --> 01:01:02,000\npause"));

    let vtt = format_vtt(&words, false);
    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(vtt.contains("01:01:01.250 --> 01:01:02.000\npause"));

    // CJK no_space joins characters without spaces.
    let zh = vec![
        WordTimestamp {
            text: "你".into(),
            start: 0.0,
            end: 0.2,
            score: None,
        },
        WordTimestamp {
            text: "好".into(),
            start: 0.2,
            end: 0.4,
            score: None,
        },
    ];
    let zh_vtt = format_vtt(&zh, true);
    assert!(zh_vtt.contains("你好"));
}

#[test]
fn e2e_asr_lora_config_and_sample_validation_boundaries() {
    let base = AsrLoraConfig::default();
    assert!(base.validate().is_ok());

    let bad_configs = [
        AsrLoraConfig {
            rank: 0,
            ..base.clone()
        },
        AsrLoraConfig {
            rank: 513,
            ..base.clone()
        },
        AsrLoraConfig {
            alpha: 0.0,
            ..base.clone()
        },
        AsrLoraConfig {
            alpha: f32::NAN,
            ..base.clone()
        },
        AsrLoraConfig {
            lr: -1e-3,
            ..base.clone()
        },
        AsrLoraConfig {
            weight_decay: -0.01,
            ..base.clone()
        },
        AsrLoraConfig {
            kl_coef: -0.1,
            ..base.clone()
        },
        AsrLoraConfig {
            epochs: 0,
            ..base.clone()
        },
    ];
    for cfg in bad_configs {
        assert!(matches!(cfg.validate(), Err(EngineError::Config(_))));
    }

    assert!(matches!(
        AsrLoraTrainer::new(0, 16, base.clone()),
        Err(EngineError::Config(_))
    ));

    let bad_samples = [
        // 0 tokens
        AsrTrainingSample {
            hidden_states: vec![],
            base_logits: vec![],
            target_ids: vec![],
            hidden_size: 4,
            vocab_size: 8,
        },
        // dim mismatch
        AsrTrainingSample {
            hidden_states: vec![0.0; 8],
            base_logits: vec![0.0; 8],
            target_ids: vec![1],
            hidden_size: 8,
            vocab_size: 8,
        },
        // buffer len mismatch
        AsrTrainingSample {
            hidden_states: vec![0.0; 3],
            base_logits: vec![0.0; 8],
            target_ids: vec![1],
            hidden_size: 4,
            vocab_size: 8,
        },
        // out of vocab target id
        AsrTrainingSample {
            hidden_states: vec![0.0; 4],
            base_logits: vec![0.0; 8],
            target_ids: vec![8],
            hidden_size: 4,
            vocab_size: 8,
        },
    ];
    for sample in bad_samples {
        assert!(matches!(sample.validate(4, 8), Err(EngineError::Config(_))));
    }
}

#[test]
fn e2e_asr_lora_trainer_convergence_and_kl_anchoring_determinism() {
    let (d, v) = (16_usize, 32_usize);
    let sample = AsrTrainingSample {
        hidden_states: (0..4 * d).map(|i| ((i as f32) * 0.37).sin()).collect(),
        base_logits: vec![0.0_f32; 4 * v],
        target_ids: vec![3, 7, 15, 29],
        hidden_size: d,
        vocab_size: v,
    };

    let cfg = AsrLoraConfig {
        rank: 4,
        alpha: 8.0,
        lr: 5e-2,
        weight_decay: 1e-3,
        kl_coef: 0.05,
        epochs: 25,
        max_grad_norm: 1.0,
        seed: 2026,
    };

    let mut t1 = AsrLoraTrainer::new(d, v, cfg.clone()).unwrap_or_else(|e| panic!("{e}"));
    let mut t2 = AsrLoraTrainer::new(d, v, cfg).unwrap_or_else(|e| panic!("{e}"));
    let h1 = t1
        .fit(std::slice::from_ref(&sample))
        .unwrap_or_else(|e| panic!("{e}"));
    let h2 = t2
        .fit(std::slice::from_ref(&sample))
        .unwrap_or_else(|e| panic!("{e}"));

    assert_eq!(h1.len(), 25);
    assert!(h1[24].ce_loss < h1[0].ce_loss * 0.25);
    assert!((h1[24].token_accuracy - 1.0).abs() < 1e-6);
    assert!(h1[24].kl_loss.is_finite() && h1[24].kl_loss > 0.0);
    assert_eq!(t1.a_weights(), t2.a_weights());
    assert_eq!(t1.b_weights(), t2.b_weights());
    assert!((h1[24].total_loss - h2[24].total_loss).abs() < 1e-12);
}

#[test]
fn e2e_asr_lora_export_load_roundtrip_and_blake3_tamper_detection() {
    let dir = tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let out_dir = dir.path().join("adapter");

    let (d, v) = (16_usize, 32_usize);
    let sample = AsrTrainingSample {
        hidden_states: (0..2 * d).map(|i| ((i as f32) * 0.21).cos()).collect(),
        base_logits: vec![0.0_f32; 2 * v],
        target_ids: vec![5, 11],
        hidden_size: d,
        vocab_size: v,
    };
    let cfg = AsrLoraConfig {
        rank: 4,
        alpha: 8.0,
        lr: 3e-2,
        epochs: 8,
        ..AsrLoraConfig::default()
    };
    let mut trainer = AsrLoraTrainer::new(d, v, cfg).unwrap_or_else(|e| panic!("{e}"));
    let _ = trainer.fit(&[sample]).unwrap_or_else(|e| panic!("{e}"));

    let exported = trainer
        .export_adapter(&out_dir, "synthetic/cohere-tiny")
        .unwrap_or_else(|e| panic!("export failed: {e}"));
    let (loaded_info, loaded_a, loaded_b) =
        load_asr_lora_adapter(&out_dir).unwrap_or_else(|e| panic!("load failed: {e}"));
    assert_eq!(loaded_info.adapter_blake3, exported.adapter_blake3);
    assert_eq!(loaded_info.rank, 4);
    assert_eq!(loaded_a.len(), 4 * d);
    assert_eq!(loaded_b.len(), v * 4);
    for (orig, got) in trainer.a_weights().iter().zip(&loaded_a) {
        assert!((orig - got).abs() < 2e-2, "A BF16 drift: {orig} vs {got}");
    }

    // Tamper 1 byte in safetensors -> BLAKE3 check must reject!
    let st_path = out_dir.join("asr_lora.safetensors");
    let mut raw = std::fs::read(&st_path).unwrap_or_else(|e| panic!("{e}"));
    let last = raw.len() - 1;
    raw[last] ^= 0xFF;
    std::fs::write(&st_path, raw).unwrap_or_else(|e| panic!("{e}"));

    let err = load_asr_lora_adapter(&out_dir);
    assert!(
        matches!(err, Err(EngineError::Config(ref msg)) if msg.contains("BLAKE3 mismatch")),
        "expected BLAKE3 tamper error, got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// C. Synthetic Tiny FastConformer + Decoder + Metal Runtime E2E (Tests 21-30)
// ---------------------------------------------------------------------------

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{collections::BTreeMap, sync::Arc};

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::{TempDir, tempdir};
    use tensa_cohere_asr::{
        core::{MelSpectrogram, extract_log_mel},
        engine::{
            AsrLoraConfig, AsrLoraTrainer, AsrTrainingSample, EngineConfig, EngineError, Language,
            MelConfig, ModelConfig, Precision, TranscribeEngine, TranscribeOptions, TranscriptMode,
            model::CohereAsrModel,
        },
        metal_runtime::{MetalContext, MetalError, MetalOps},
    };

    use super::{build_minimal_word_tokenizer_json, encode_wav_pcm16, sine_wave};

    const D_ENC: usize = 128; // 2 heads * 64, multiple of 64 for Q8/Q4
    const ENC_LAYERS: usize = 2;
    const ENC_HEADS: usize = 2;
    const ENC_INTER: usize = 256;
    const C_SUB: usize = 16;
    const NUM_MELS: usize = 128;
    const CONV_K: usize = 9;

    const D_DEC: usize = 128; // 2 q_heads * 64, 1 kv_head * 64
    const DEC_LAYERS: usize = 2;
    const DEC_Q_HEADS: usize = 2;
    const DEC_KV_HEADS: usize = 1;
    const DEC_HEAD_DIM: usize = 64;
    const DEC_INTER: usize = 256;
    const VOCAB_SIZE: usize = 64;

    const CTC_VOCAB: usize = 32;
    const C_ALIGN: usize = 32; // multiple of 4 for boundary v4 kernels
    const SUB_FACTOR: usize = 8;

    fn bf16_bytes_sin(count: usize, seed: f32, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = (((i as f32) * 0.031 + seed).sin()) * scale;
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

    fn build_synthetic_asr_checkpoint() -> TempDir {
        let dir = tempdir().unwrap_or_else(|e| panic!("tempdir failed: {e}"));
        std::fs::create_dir_all(dir.path().join("alignment_tokenizer"))
            .unwrap_or_else(|e| panic!("mkdir alignment_tokenizer: {e}"));

        // 1. config.json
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

        // 2. tokenizer.json (64 tokens: specials + language slots + words)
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
            ("um".into(), 29),
            ("clean".into(), 30),
            ("tensa".into(), 31),
        ];
        for id in 32..VOCAB_SIZE as u32 {
            words.push((format!("tok{id}"), id));
        }
        let word_refs: Vec<(&str, u32)> = words.iter().map(|(s, id)| (s.as_str(), *id)).collect();
        let tok_json = build_minimal_word_tokenizer_json(&word_refs, &specials);
        std::fs::write(dir.path().join("tokenizer.json"), tok_json)
            .unwrap_or_else(|e| panic!("write tokenizer.json: {e}"));

        // 3. alignment_tokenizer/tokenizer.json (32 CTC tokens, blank = "▁" at id 0)
        let mut align_words: Vec<(String, u32)> = vec![
            ("hello".into(), 2),
            ("world".into(), 3),
            ("audio".into(), 4),
            ("speech".into(), 5),
            ("test".into(), 6),
            ("um".into(), 7),
            ("clean".into(), 8),
            ("tensa".into(), 9),
        ];
        for id in 10..CTC_VOCAB as u32 {
            align_words.push((format!("a{id}"), id));
        }
        let align_refs: Vec<(&str, u32)> = align_words
            .iter()
            .map(|(s, id)| (s.as_str(), *id))
            .collect();
        let align_tok_json =
            build_minimal_word_tokenizer_json(&align_refs, &[("▁", 0), ("<unk>", 1)]);
        std::fs::write(
            dir.path().join("alignment_tokenizer/tokenizer.json"),
            align_tok_json,
        )
        .unwrap_or_else(|e| panic!("write alignment tokenizer: {e}"));

        // 4. model.safetensors
        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let add = |t: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                   name: &str,
                   shape: Vec<usize>,
                   seed: f32| {
            let elems: usize = shape.iter().product();
            t.insert(name.to_owned(), (shape, bf16_bytes_sin(elems, seed, 0.04)));
        };
        let add_const = |t: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                         name: &str,
                         shape: Vec<usize>,
                         val: f32| {
            let elems: usize = shape.iter().product();
            t.insert(name.to_owned(), (shape, bf16_bytes_const(elems, val)));
        };

        // Subsampler (3 stride-2 stages: 128 -> 64 -> 32 -> 16)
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

        // FastConformer Encoder layers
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
        add(
            &mut tensors,
            "transf_decoder._decoder.embedding.token_embedding.weight",
            vec![VOCAB_SIZE, D_DEC],
            9.5,
        );

        // Transformer Decoder layers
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

        // Alignment heads (CTC at layer 0, Boundary at layer 1, 2 dilated blocks [1, 2])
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

    #[test]
    fn e2e_metal_synthetic_conformer_encode_and_alignment_head_shapes() {
        let dir = build_synthetic_asr_checkpoint();
        let cfg = ModelConfig::load_from_dir(dir.path()).unwrap_or_else(|e| panic!("{e}"));
        let mut model = CohereAsrModel::load(dir.path(), cfg, Precision::Bf16)
            .unwrap_or_else(|e| panic!("load model: {e}"));

        let wav = sine_wave(440.0, 16_000, 1.0, 0.3);
        let mel = extract_log_mel(&wav, &MelConfig::default(), 0.0)
            .unwrap_or_else(|e| panic!("extract_log_mel: {e}"));

        let with_align = model
            .encode_chunk(&mel, true)
            .unwrap_or_else(|e| panic!("encode_chunk(true): {e}"));
        assert_eq!(with_align.valid_mel_frames, mel.valid_frames);
        assert!(with_align.valid_enc_frames > 0);
        let ctc = with_align
            .ctc_logits
            .as_ref()
            .unwrap_or_else(|| panic!("missing ctc logits"));
        assert_eq!(ctc.len(), with_align.valid_enc_frames * CTC_VOCAB);
        assert!(ctc.iter().all(|v| v.is_finite()));

        let wb = with_align
            .boundary_logits
            .as_ref()
            .unwrap_or_else(|| panic!("missing boundary logits"));
        assert_eq!(wb.len(), with_align.valid_mel_frames * 2);
        assert!(wb.iter().all(|v| v.is_finite()));

        let no_align = model
            .encode_chunk(&mel, false)
            .unwrap_or_else(|e| panic!("encode_chunk(false): {e}"));
        assert!(no_align.ctc_logits.is_none());
        assert!(no_align.boundary_logits.is_none());
        assert_eq!(no_align.valid_enc_frames, with_align.valid_enc_frames);
    }

    #[test]
    fn e2e_metal_greedy_decode_determinism_and_max_new_tokens_cap() {
        let dir = build_synthetic_asr_checkpoint();
        let cfg = ModelConfig::load_from_dir(dir.path()).unwrap_or_else(|e| panic!("{e}"));
        let mut model = CohereAsrModel::load(dir.path(), cfg, Precision::Bf16)
            .unwrap_or_else(|e| panic!("load model: {e}"));

        let wav = sine_wave(520.0, 16_000, 0.8, 0.25);
        let mel =
            extract_log_mel(&wav, &MelConfig::default(), 0.0).unwrap_or_else(|e| panic!("{e}"));
        let _ = model
            .encode_chunk(&mel, false)
            .unwrap_or_else(|e| panic!("{e}"));

        let prompt = [4_u32, 5, 6, 7, 8, 11];
        let d1 = model
            .decode_cached(&prompt, 8, 0.0, None)
            .unwrap_or_else(|e| panic!("{e}"));
        let d2 = model
            .decode_cached(&prompt, 8, 0.0, None)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(d1.token_ids, d2.token_ids);
        assert!(d1.token_ids.len() <= 8);

        // Zero cap returns empty immediately.
        let empty = model
            .decode_cached(&prompt, 0, 0.0, None)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(empty.token_ids.is_empty());

        // Callback returning false halts after 1 token.
        let mut seen = 0_usize;
        let mut cb = |_tok: u32| {
            seen += 1;
            false
        };
        let stopped = model
            .decode_cached(&prompt, 8, 0.0, Some(&mut cb))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(stopped.token_ids.len() <= 1);
    }

    #[test]
    fn e2e_metal_kv_cache_reset_and_reuse_across_distinct_audio_transcriptions() {
        let dir = build_synthetic_asr_checkpoint();
        let mut engine = TranscribeEngine::from_local(
            dir.path(),
            EngineConfig::default().with_model("synthetic-tiny"),
        )
        .unwrap_or_else(|e| panic!("engine load: {e}"));

        let wav_a = sine_wave(440.0, 16_000, 0.7, 0.35);
        let wav_b = sine_wave(1760.0, 16_000, 0.9, 0.25);
        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 6;
        opts.timestamps = true;

        let res_a1 = engine
            .transcribe_samples_16k(&wav_a, &opts)
            .unwrap_or_else(|e| panic!("a1: {e}"));
        let _res_b = engine
            .transcribe_samples_16k(&wav_b, &opts)
            .unwrap_or_else(|e| panic!("b: {e}"));
        let res_a2 = engine
            .transcribe_samples_16k(&wav_a, &opts)
            .unwrap_or_else(|e| panic!("a2: {e}"));

        assert_eq!(res_a1.text, res_a2.text);
        assert_eq!(res_a1.words, res_a2.words);
        assert_eq!(res_a1.metrics.output_tokens, res_a2.metrics.output_tokens);
    }

    #[test]
    fn e2e_metal_dual_decode_lockstep_matches_independent_single_decodes() {
        let dir = build_synthetic_asr_checkpoint();
        let cfg = ModelConfig::load_from_dir(dir.path()).unwrap_or_else(|e| panic!("{e}"));
        let mut model = CohereAsrModel::load(dir.path(), cfg, Precision::Bf16)
            .unwrap_or_else(|e| panic!("load: {e}"));

        let wav = sine_wave(660.0, 16_000, 0.6, 0.3);
        let mel =
            extract_log_mel(&wav, &MelConfig::default(), 0.0).unwrap_or_else(|e| panic!("{e}"));
        let _ = model
            .encode_chunk(&mel, false)
            .unwrap_or_else(|e| panic!("{e}"));

        let prompt_v = [4_u32, 5, 6, 7, 8, 11]; // Verbatim + En
        let prompt_c = [4_u32, 5, 6, 7, 9, 11]; // Clean + En

        let single_v = model
            .decode_cached(&prompt_v, 6, 0.0, None)
            .unwrap_or_else(|e| panic!("{e}"));
        let single_c = model
            .decode_cached(&prompt_c, 6, 0.0, None)
            .unwrap_or_else(|e| panic!("{e}"));
        let (dual_v, dual_c) = model
            .decode_cached_dual(&prompt_v, &prompt_c, 6, 0.0)
            .unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(dual_v.token_ids, single_v.token_ids);
        assert_eq!(dual_c.token_ids, single_c.token_ids);
    }

    #[test]
    fn e2e_metal_transcribe_engine_end_to_end_bytes_file_dual_and_align() {
        let dir = build_synthetic_asr_checkpoint();
        let mut engine = TranscribeEngine::from_local(
            dir.path(),
            EngineConfig::default().with_model("synthetic-tiny"),
        )
        .unwrap_or_else(|e| panic!("engine load: {e}"));

        assert_eq!(engine.model_id(), "synthetic-tiny");
        assert!(engine.aot_metallib_kb() > 0);
        assert!(engine.residency_bytes() > 0);
        assert_eq!(engine.decoder_dims(), (D_DEC, VOCAB_SIZE));

        let wav = sine_wave(440.0, 16_000, 0.8, 0.3);
        let wav_bytes = encode_wav_pcm16(&wav, 1, 16_000);
        let wav_path = dir.path().join("sample.wav");
        std::fs::write(&wav_path, &wav_bytes).unwrap_or_else(|e| panic!("{e}"));

        let mut opts = TranscribeOptions::default();
        opts.language = Language::En;
        opts.max_new_tokens = 4;

        let by_bytes = engine
            .transcribe_bytes(&wav_bytes, Some("wav"), &opts)
            .unwrap_or_else(|e| panic!("transcribe_bytes: {e}"));
        let by_file = engine
            .transcribe_file(&wav_path, &opts)
            .unwrap_or_else(|e| panic!("transcribe_file: {e}"));
        assert_eq!(by_bytes.text, by_file.text);
        assert_eq!(by_bytes.metrics.num_chunks, 1);

        let dual = engine
            .transcribe_dual_bytes(&wav_bytes, Some("wav"), Language::En, true)
            .unwrap_or_else(|e| panic!("transcribe_dual_bytes: {e}"));
        assert_eq!(dual.language, Language::En);
        assert_eq!(dual.metrics.num_chunks, 1);

        // Decoder-free forced alignment must run 0 decoder tokens and 0 decoder_ms.
        let aligned = engine
            .align_file(&wav_path, "hello world", Language::En)
            .unwrap_or_else(|e| panic!("align_file: {e}"));
        assert_eq!(aligned.text, "hello world");
        assert_eq!(aligned.words.len(), 2);
        assert_eq!(aligned.metrics.output_tokens, 0);
        assert!((aligned.metrics.decoder_ms - 0.0).abs() < 1e-9);
    }

    #[test]
    fn e2e_metal_prompt_ids_include_exact_language_and_mode_slots() {
        let dir = build_synthetic_asr_checkpoint();
        let engine = TranscribeEngine::from_local(dir.path(), EngineConfig::default())
            .unwrap_or_else(|e| panic!("engine load: {e}"));

        let en_v = engine
            .build_prompt_ids(Language::En, TranscriptMode::Verbatim)
            .unwrap_or_else(|e| panic!("{e}"));
        let en_c = engine
            .build_prompt_ids(Language::En, TranscriptMode::Clean)
            .unwrap_or_else(|e| panic!("{e}"));
        let zh_v = engine
            .build_prompt_ids(Language::Zh, TranscriptMode::Verbatim)
            .unwrap_or_else(|e| panic!("{e}"));
        let auto_v = engine
            .build_prompt_ids(Language::Auto, TranscriptMode::Verbatim)
            .unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(en_v, vec![4, 5, 6, 7, 8, 11]);
        assert_eq!(en_c, vec![4, 5, 6, 7, 9, 11]);
        assert_eq!(zh_v, vec![4, 5, 6, 7, 8, 12]);
        assert_eq!(auto_v, vec![4, 5, 6, 7, 8, 10]);
    }

    #[test]
    fn e2e_metal_quantized_q8_and_q4_model_load_and_forward_finite() {
        let dir = build_synthetic_asr_checkpoint();
        let wav = sine_wave(440.0, 16_000, 0.5, 0.3);
        let mel =
            extract_log_mel(&wav, &MelConfig::default(), 0.0).unwrap_or_else(|e| panic!("{e}"));

        for precision in [Precision::Q8, Precision::Q4] {
            let cfg = ModelConfig::load_from_dir(dir.path()).unwrap_or_else(|e| panic!("{e}"));
            let mut model = CohereAsrModel::load(dir.path(), cfg, precision)
                .unwrap_or_else(|e| panic!("load {precision:?}: {e}"));
            assert_eq!(model.precision(), precision);
            let enc = model
                .encode_chunk(&mel, true)
                .unwrap_or_else(|e| panic!("encode {precision:?}: {e}"));
            assert!(
                enc.ctc_logits
                    .as_ref()
                    .is_some_and(|v| !v.is_empty() && v.iter().all(|x| x.is_finite()))
            );
            let dec = model
                .decode_cached(&[4, 5, 6, 7, 8, 11], 4, 0.0, None)
                .unwrap_or_else(|e| panic!("decode {precision:?}: {e}"));
            assert!(dec.token_ids.len() <= 4);
        }
    }

    #[test]
    fn e2e_metal_teacher_forcing_and_lm_head_lora_fusion_updates_logits() {
        let dir = build_synthetic_asr_checkpoint();
        let mut engine = TranscribeEngine::from_local(dir.path(), EngineConfig::default())
            .unwrap_or_else(|e| panic!("engine load: {e}"));

        let wav = sine_wave(440.0, 16_000, 0.6, 0.3);
        let wav_path = dir.path().join("train.wav");
        std::fs::write(&wav_path, encode_wav_pcm16(&wav, 1, 16_000))
            .unwrap_or_else(|e| panic!("{e}"));

        let sample: AsrTrainingSample = engine
            .extract_training_sample(
                &wav_path,
                "hello world",
                Language::En,
                TranscriptMode::Verbatim,
            )
            .unwrap_or_else(|e| panic!("extract_training_sample: {e}"));
        assert_eq!(sample.hidden_size, D_DEC);
        assert_eq!(sample.vocab_size, VOCAB_SIZE);
        assert_eq!(sample.num_tokens(), 3); // "hello", "world", EOS
        let target_tok = sample.target_ids[0] as usize;
        let pre_logit = sample.base_logits[target_tok];

        let mut trainer = AsrLoraTrainer::new(
            D_DEC,
            VOCAB_SIZE,
            AsrLoraConfig {
                rank: 4,
                alpha: 16.0,
                lr: 5e-2,
                kl_coef: 0.0,
                epochs: 20,
                ..AsrLoraConfig::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let _ = trainer.fit(&[sample]).unwrap_or_else(|e| panic!("{e}"));

        let adapter_dir = dir.path().join("fused_lora");
        let _ = trainer
            .export_adapter(&adapter_dir, "synthetic-tiny")
            .unwrap_or_else(|e| panic!("{e}"));
        let info = engine
            .apply_lora(&adapter_dir)
            .unwrap_or_else(|e| panic!("apply_lora: {e}"));
        assert_eq!(info.rank, 4);

        let post = engine
            .extract_training_sample(
                &wav_path,
                "hello world",
                Language::En,
                TranscriptMode::Verbatim,
            )
            .unwrap_or_else(|e| panic!("post extract: {e}"));
        let post_logit = post.base_logits[target_tok];
        assert!(
            post_logit > pre_logit + 0.5,
            "expected LoRA fusion to boost target logit: pre={pre_logit} post={post_logit}"
        );
    }

    #[test]
    fn e2e_metal_kernel_parity_rmsnorm_swiglu_and_argmax_vs_cpu() {
        let ctx = Arc::new(MetalContext::new().unwrap_or_else(|e| panic!("MetalContext: {e}")));
        let ops = MetalOps::new(ctx.clone()).unwrap_or_else(|e| panic!("MetalOps: {e}"));

        // 1. RMSNorm parity vs CPU FP32 reference.
        let (rows, dim) = (4_usize, 64_usize);
        let eps = 1e-5_f32;
        let x_f32: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32) * 0.17).sin() * 0.8)
            .collect();
        let w_f32: Vec<f32> = (0..dim)
            .map(|i| 0.75 + ((i as f32) * 0.09).cos() * 0.25)
            .collect();
        let x_bf: Vec<u16> = x_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let w_bf: Vec<u16> = w_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

        let x_buf = ctx
            .buffer_from_slice(&x_bf)
            .unwrap_or_else(|e| panic!("{e}"));
        let w_buf = ctx
            .buffer_from_slice(&w_bf)
            .unwrap_or_else(|e| panic!("{e}"));
        let y_buf = ctx
            .alloc_buffer(rows * dim * 2)
            .unwrap_or_else(|e| panic!("{e}"));

        // 2. SwiGLU split parity vs CPU reference.
        let gu_f32: Vec<f32> = (0..rows * 2 * dim)
            .map(|i| ((i as f32) * 0.11).cos() * 0.6)
            .collect();
        let gu_bf: Vec<u16> = gu_f32
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect();
        let gu_buf = ctx
            .buffer_from_slice(&gu_bf)
            .unwrap_or_else(|e| panic!("{e}"));
        let sw_buf = ctx
            .alloc_buffer(rows * dim * 2)
            .unwrap_or_else(|e| panic!("{e}"));

        // 3. Argmax BF16 parity on known peak index 97 out of 160.
        let vocab = 160_usize;
        let mut logits_bf: Vec<u16> = (0..vocab)
            .map(|i| bf16::from_f32(-1.0 + (i as f32) * 0.002).to_bits())
            .collect();
        logits_bf[97] = bf16::from_f32(4.25).to_bits();
        let l_buf = ctx
            .buffer_from_slice(&logits_bf)
            .unwrap_or_else(|e| panic!("{e}"));
        let vals_buf = ctx.alloc_buffer(64 * 4).unwrap_or_else(|e| panic!("{e}"));
        let idxs_buf = ctx.alloc_buffer(64 * 4).unwrap_or_else(|e| panic!("{e}"));
        let out_buf = ctx.alloc_buffer(16).unwrap_or_else(|e| panic!("{e}"));

        let batch = ctx.begin_batch().unwrap_or_else(|e| panic!("{e}"));
        ops.rmsnorm(&batch, &x_buf, 0, &w_buf, &y_buf, 0, rows, dim, eps)
            .unwrap_or_else(|e| panic!("rmsnorm: {e}"));
        ops.swiglu_split(&batch, &gu_buf, 0, &sw_buf, 0, rows, dim)
            .unwrap_or_else(|e| panic!("swiglu: {e}"));
        ops.argmax_bf16(&batch, &l_buf, 0, &vals_buf, &idxs_buf, &out_buf, vocab)
            .unwrap_or_else(|e| panic!("argmax: {e}"));
        batch.commit_and_wait().unwrap_or_else(|e| panic!("{e}"));

        let y_got: Vec<u16> = y_buf
            .read_vec(0, rows * dim)
            .unwrap_or_else(|e| panic!("{e}"));
        for r in 0..rows {
            let row = &x_f32[r * dim..(r + 1) * dim];
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / (dim as f32) + eps).sqrt();
            for c in 0..dim {
                let want = (row[c] / rms) * w_f32[c];
                let got = bf16::from_bits(y_got[r * dim + c]).to_f32();
                assert!(
                    (got - want).abs() < 2e-2,
                    "rmsnorm mismatch at ({r},{c}): got={got} want={want}"
                );
            }
        }

        let sw_got: Vec<u16> = sw_buf
            .read_vec(0, rows * dim)
            .unwrap_or_else(|e| panic!("{e}"));
        for r in 0..rows {
            let row = &gu_f32[r * 2 * dim..(r + 1) * 2 * dim];
            for c in 0..dim {
                let gate = row[c];
                let up = row[dim + c];
                let silu = gate / (1.0 + (-gate).exp());
                let want = silu * up;
                let got = bf16::from_bits(sw_got[r * dim + c]).to_f32();
                assert!(
                    (got - want).abs() < 2e-2,
                    "swiglu mismatch at ({r},{c}): got={got} want={want}"
                );
            }
        }

        let best: Vec<u32> = out_buf.read_vec(0, 1).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(best[0], 97);
    }

    #[test]
    fn e2e_metal_model_rejects_oversized_mel_chunk_and_corrupt_safetensors() {
        let dir = build_synthetic_asr_checkpoint();
        let cfg = ModelConfig::load_from_dir(dir.path()).unwrap_or_else(|e| panic!("{e}"));
        let mut model = CohereAsrModel::load(dir.path(), cfg.clone(), Precision::Bf16)
            .unwrap_or_else(|e| panic!("{e}"));

        // Oversized mel (> 4096 frames) must return MetalError::Shape cleanly.
        let huge_mel = MelSpectrogram {
            total_frames: 4097,
            valid_frames: 4096,
            num_mel_bins: NUM_MELS,
            data: vec![0.0_f32; 4097 * NUM_MELS],
        };
        assert!(matches!(
            model.encode_chunk(&huge_mel, false),
            Err(EngineError::Metal(MetalError::Shape(_)))
        ));

        // Corrupt safetensors file -> clean MetalError::Safetensors error.
        let bad_dir = tempdir().unwrap_or_else(|e| panic!("{e}"));
        std::fs::copy(
            dir.path().join("config.json"),
            bad_dir.path().join("config.json"),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        std::fs::write(
            bad_dir.path().join("model.safetensors"),
            b"corrupted_header",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(matches!(
            CohereAsrModel::load(bad_dir.path(), cfg, Precision::Bf16),
            Err(EngineError::Metal(MetalError::Safetensors(_)))
        ));
    }
}
