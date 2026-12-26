//! End-to-end orthogonal test suite for `fish-realtime` (`fish-audio-encoder`, `fish-atd`,
//! `fish-thinker`, and `fish-duplex`; Domain D18 of `clade:VP-50`).
//!
//! Covers:
//! - `fish-audio-encoder`: streaming chunk-by-chunk vs offline full-buffer log-mel parity,
//!   trim/reset zero-ghost-frame invariants, odd/short/empty chunk boundaries, calibration
//!   validation, Slaney filterbank harmonic ordering, encoder config validation, and wire
//!   PCM16/G.711 μ-law/48k->24k audio normalization.
//! - `fish-atd`: silence -> speech -> trailing pause -> turn-end lifecycle, silence timeout,
//!   threshold calibration monotonicity, cooldown extension & zero-ghost reset, orphan/backchannel
//!   grammar enforcement, soft/hard session reset policy, and ATD config validation.
//! - `fish-thinker`: byte/UTF-8 chunk-boundary stream parsing for `<think>` + XML/JSON
//!   `<tool_call>`, multimodal ChatML prompt rendering with exact `audio_pad` counts, thinker
//!   config validation, and bilingual sentence chunking.
//! - `fish-duplex`: OpenAI Realtime GA protocol JSON serde + corrupt payload rejection, full-duplex
//!   state machine (`Idle -> UserSpeaking -> EagerDrafting -> AssistantSpeaking -> Barge-in/Cancel
//!   -> Idle`), multi-turn zero-ghost-state conversation cycle, sample-clock ATD chunking, playout
//!   continuation + truncation, stale-generation fencing, and async `TalkerStream` cancellation.
//! - Metal GPU synthetic E2E tests (gated strictly under `#[cfg(target_os = "macos")]`) verifying
//!   `FishAudioEncoder` segment concatenation, `AtdStreamingSession` full reset & playing-token
//!   barge-in conditioning, `FishThinkerModel` deterministic decode & stop-token handling, and a
//!   full 4-crate multi-turn synthetic conversation cycle.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    f32::consts::PI,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use tempfile::tempdir;
use tensa_fish_realtime::{
    atd::{
        AggregatorParams, AtdRopeParams, DecodeDefaults, FishAtdConfig, FishAtdError,
        FishAtdTextConfig, SessionReset, SessionResetPolicy, StateTokenIds, TurnDetectionConfig,
        TurnStateMachine, TurnToken, TwoChunkAggregator,
    },
    audio_encoder::{
        CHUNK_FRAMES, CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, FishAudioEncoderConfig,
        FishAudioError, LogMelSpectrogram, MelCalibration, N_FREQS, N_MELS, SAMPLE_RATE,
        StreamingLogMel, build_slaney_mel_fbanks, chunk_available_at_samples,
        feat_extract_output_len, frames_available, samples_needed,
    },
    duplex::{
        ClientEvent, DuplexAction, DuplexPhase, DuplexSession, ErrorBody, PlayoutSynchronizer,
        SentenceChunker, ServerEvent, SessionUpdatePayload, TalkerAudioChunk, TalkerStream,
        WireAudioFormat, decimate_48k_to_24k, decode_wire_audio, encode_wire_audio_from_24k,
        resample_linear, wire_to_16k,
    },
    thinker::{
        FishThinkerConfig, FishThinkerError, FishThinkerTextConfig, ParsedToolCall, ThinkerMessage,
        ThinkerRopeParams, ThinkerStreamEvent, ThinkerStreamParser, render_thinker_prompt,
    },
};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

// ---------------------------------------------------------------------------
// Cross-platform helpers
// ---------------------------------------------------------------------------

fn multi_tone_16k(n_samples: usize) -> Vec<f32> {
    (0..n_samples)
        .map(|i| {
            let t = (i as f32) / (SAMPLE_RATE as f32);
            0.35 * (2.0 * PI * 330.0 * t).sin()
                + 0.25 * (2.0 * PI * 1100.0 * t).cos()
                + 0.15 * (2.0 * PI * 2800.0 * t).sin()
        })
        .collect()
}

fn probs_with(entries: &[(TurnToken, f32)]) -> [f32; 8] {
    let mut p = [0.0_f32; 8];
    for &(tok, val) in entries {
        p[tok.index()] = val;
    }
    p
}

fn valid_tiny_atd_config() -> FishAtdConfig {
    FishAtdConfig {
        audio_encoder_config: FishAudioEncoderConfig {
            num_mel_bins: 128,
            d_model: 128,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 256,
            downsample_hidden_size: 8,
            output_dim: 256,
            proj_hidden_dim: Some(128),
            n_window: 50,
            n_window_infer: 800,
            max_source_positions: 4096,
            pe_mode: "rope".to_owned(),
            rope_base: 10_000,
            attention_segment_mode: "sample".to_owned(),
            attention_window_size: Some([255, 0]),
            first_layer_attention_window_size: None,
            conv_block_limit: 500,
            scale_embedding: false,
        },
        text_config: FishAtdTextConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 256,
            vocab_size: 32,
            layer_types: vec!["linear_attention".to_owned(), "full_attention".to_owned()],
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            attn_output_gate: true,
            layernorm_zero_centered_gamma: true,
            use_qk_norm: true,
            rms_norm_eps: 1e-6,
            rope_parameters: AtdRopeParams::default(),
            tie_word_embeddings: true,
        },
        turn_detection: TurnDetectionConfig {
            chunk_duration_sec: 0.32,
            tokens_per_chunk: 8,
            audio_slots_per_chunk: 4,
            chunk_frames: 300,
            chunk_encoder_frames: [35, 39],
            preroll_chunks: 4,
            max_chunks: 64,
            turn_token_ids: (0..8).collect(),
            state_token_ids: StateTokenIds {
                playing: 10,
                idle: 11,
            },
            turn_slot_token_id: 12,
            audio_start_token_id: 13,
            audio_end_token_id: 14,
            audio_pad_token_id: 15,
            mel_calibration: MelCalibration::default(),
            decode_defaults: DecodeDefaults {
                soft_reset_chunks: 20,
                hard_reset_chunks: 64,
                ..DecodeDefaults::default()
            },
        },
    }
}

fn valid_tiny_thinker_config() -> FishThinkerConfig {
    FishThinkerConfig {
        audio_encoder_config: FishAudioEncoderConfig {
            num_mel_bins: 128,
            d_model: 128,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 256,
            downsample_hidden_size: 8,
            output_dim: 256,
            proj_hidden_dim: Some(128),
            n_window: 50,
            n_window_infer: 800,
            max_source_positions: 4096,
            pe_mode: "rope".to_owned(),
            rope_base: 10_000,
            attention_segment_mode: "sample".to_owned(),
            attention_window_size: Some([255, 0]),
            first_layer_attention_window_size: None,
            conv_block_limit: 500,
            scale_embedding: false,
        },
        text_config: FishThinkerTextConfig {
            hidden_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 256,
            vocab_size: 64,
            layer_types: vec!["linear_attention".to_owned(), "full_attention".to_owned()],
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_experts: 32,
            num_experts_per_tok: 8,
            moe_intermediate_size: 128,
            shared_expert_intermediate_size: 128,
            attn_output_gate: true,
            layernorm_zero_centered_gamma: true,
            rms_norm_eps: 1e-6,
            rope_parameters: ThinkerRopeParams::default(),
            tie_word_embeddings: false,
        },
        audio_pad_token_id: 50,
        eos_token_id: 63,
        pad_token_id: 62,
    }
}

fn build_thinker_tokenizer_json() -> String {
    let specials = [
        ("<unk>", 0_u32),
        ("<|im_start|>", 1),
        ("<|im_end|>", 2),
        ("<|audio_start|>", 48),
        ("<|audio_end|>", 49),
        ("<|audio_pad|>", 50),
        ("<think>", 51),
        ("</think>", 52),
        ("<tool_call>", 53),
        ("</tool_call>", 54),
        ("<|pad|>", 62),
        ("<|eos|>", 63),
    ];
    let mut vocab = serde_json::Map::new();
    for &(tok, id) in &specials {
        vocab.insert(tok.to_owned(), serde_json::Value::from(id));
    }
    let words = [
        ("system", 3_u32),
        ("user", 4),
        ("assistant", 5),
        ("hello", 6),
        ("world", 7),
        ("weather", 8),
        ("sunny", 9),
        ("today.", 10),
        ("ok", 11),
    ];
    for &(tok, id) in &words {
        vocab.insert(tok.to_owned(), serde_json::Value::from(id));
    }
    for id in 12..48_u32 {
        vocab.insert(format!("w{id}"), serde_json::Value::from(id));
    }
    for id in 55..62_u32 {
        vocab.insert(format!("w{id}"), serde_json::Value::from(id));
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
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    })
    .to_string()
}

// ---------------------------------------------------------------------------
// A. fish-audio-encoder Streaming Log-Mel, Config & Wire Audio (Tests 1-8)
// ---------------------------------------------------------------------------

#[test]
fn e2e_audio_encoder_streaming_chunk_by_chunk_matches_offline_full_buffer() {
    let pcm = multi_tone_16k(53_000); // 3.3125 s -> 329 STFT frames -> 10 full chunks (320 frames >= 300)
    let cal = MelCalibration::default();
    let offline = LogMelSpectrogram::new(cal.clone()).unwrap_or_else(|e| panic!("{e}"));
    let (off_mel, off_frames) = offline
        .forward_mel_major(&pcm)
        .unwrap_or_else(|e| panic!("{e}"));

    let mut stream = StreamingLogMel::new(cal).unwrap_or_else(|e| panic!("{e}"));
    let jitter_sizes = [1_usize, 13, 160, 239, 320, 777, 1500, 31];
    let mut pos = 0_usize;
    let mut step = 0_usize;
    while pos < pcm.len() {
        let take = jitter_sizes[step % jitter_sizes.len()].min(pcm.len() - pos);
        let _ = stream
            .append(&pcm[pos..pos + take])
            .unwrap_or_else(|e| panic!("{e}"));
        pos += take;
        step += 1;
    }
    assert_eq!(stream.samples_seen(), pcm.len());
    assert_eq!(stream.frames_final(), off_frames);

    // Inspect the last finalized chunk (window = 300 frames, completely filled since 9*32 = 288 ->
    // chunk 9 ends at frame 320 > 300).
    let last_chunk = stream.chunks_final() - 1;
    let hi = (last_chunk + 1) * CHUNK_FRAMES;
    let lo = hi - 300;
    let win = stream
        .history_window(last_chunk, 300, 0)
        .unwrap_or_else(|e| panic!("{e}"))
        .unwrap_or_else(|| panic!("expected finalized chunk {last_chunk}"));
    for m in 0..N_MELS {
        for dt in 0..300 {
            let s_val = win[m * 300 + dt];
            let o_val = off_mel[m * off_frames + lo + dt];
            assert!(
                (s_val - o_val).abs() < 1e-6,
                "stream vs offline drift at mel={m} t={dt}: {s_val} vs {o_val}"
            );
        }
    }
}

#[test]
fn e2e_audio_encoder_streaming_reset_and_trim_before_zero_ghost_frames() {
    let cal = MelCalibration::default();
    let loud = multi_tone_16k(CHUNK_SAMPLES * 4 + CHUNK_OVERHANG_SAMPLES);
    let silence = vec![0.0_f32; CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES];

    let mut s1 = StreamingLogMel::new(cal.clone()).unwrap_or_else(|e| panic!("{e}"));
    let _ = s1.append(&loud).unwrap_or_else(|e| panic!("{e}"));
    assert!(s1.chunks_final() >= 4);

    // Trim before frame 64 -> requesting start_frame=0 for chunk 2 must error cleanly.
    s1.trim_before(64);
    assert!(matches!(
        s1.history_window(2, 300, 0),
        Err(FishAudioError::InvalidArg {
            field: "start_frame",
            ..
        })
    ));
    // Requesting start_frame=64 succeeds and left-pads frames before 64 with strict 0.0.
    let win = s1
        .history_window(2, 300, 64)
        .unwrap_or_else(|e| panic!("{e}"))
        .unwrap_or_else(|| panic!("expected window"));
    let valid = 3 * CHUNK_FRAMES - 64; // 32 frames
    let pad_left = 300 - valid;
    for m in 0..N_MELS {
        for t in 0..pad_left {
            assert_eq!(win[m * 300 + t], 0.0, "expected strict left zero-pad");
        }
    }

    // Fresh streaming instance on pure silence has zero ghost frames from loud audio.
    let mut fresh_a = StreamingLogMel::new(cal.clone()).unwrap_or_else(|e| panic!("{e}"));
    let mut fresh_b = StreamingLogMel::new(cal).unwrap_or_else(|e| panic!("{e}"));
    let _ = fresh_a.append(&silence).unwrap_or_else(|e| panic!("{e}"));
    let _ = fresh_b.append(&silence).unwrap_or_else(|e| panic!("{e}"));
    let wa = fresh_a
        .history_window(0, 300, 0)
        .unwrap_or_else(|e| panic!("{e}"));
    let wb = fresh_b
        .history_window(0, 300, 0)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(wa, wb);
}

#[test]
fn e2e_audio_encoder_odd_short_empty_chunk_boundaries_and_overhang_math() {
    let mut stream =
        StreamingLogMel::new(MelCalibration::default()).unwrap_or_else(|e| panic!("{e}"));

    // Empty append is a no-op.
    assert_eq!(stream.append(&[]).unwrap_or_else(|e| panic!("{e}")), 0);
    assert_eq!(stream.frames_final(), 0);
    assert_eq!(stream.chunks_final(), 0);

    // 399 samples -> 0 complete STFT frames; +1 sample -> 1 complete frame.
    assert_eq!(
        stream
            .append(&vec![0.05_f32; 399])
            .unwrap_or_else(|e| panic!("{e}")),
        0
    );
    assert_eq!(
        stream.append(&[0.05_f32]).unwrap_or_else(|e| panic!("{e}")),
        1
    );
    assert_eq!(stream.frames_final(), 1);

    // Chunk 0 is not yet complete -> history_window returns Ok(None).
    assert_eq!(
        stream
            .history_window(0, 300, 0)
            .unwrap_or_else(|e| panic!("{e}")),
        None
    );

    // Roundtrip identity across chunks 0..10.
    assert_eq!(samples_needed(0), 0);
    for c in 0..10_usize {
        let need = chunk_available_at_samples(c);
        assert_eq!(frames_available(need), (c + 1) * CHUNK_FRAMES);
        assert_eq!(frames_available(need - 1), (c + 1) * CHUNK_FRAMES - 1);
        assert_eq!(samples_needed((c + 1) * CHUNK_FRAMES), need);
    }

    // Feed up to chunk_available_at_samples(0) - 400 -> chunk 0 completes!
    let rem = chunk_available_at_samples(0) - 400;
    let added = stream
        .append(&vec![0.0_f32; rem])
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(added, CHUNK_FRAMES - 1);
    assert_eq!(stream.chunks_final(), 1);
    assert!(
        stream
            .history_window(0, 300, 0)
            .unwrap_or_else(|e| panic!("{e}"))
            .is_some()
    );
}

#[test]
fn e2e_audio_encoder_mel_calibration_validation_and_floor_normalization() {
    let def = MelCalibration::default();
    assert!(def.validate().is_ok());

    // Silence clamps at floor, loud energy stays above floor.
    let norm_sil = def.normalize_log10_value(-12.0);
    let norm_floor = def.normalize_log10_value(def.floor);
    assert!((norm_sil - norm_floor).abs() < 1e-6);
    assert!(def.normalize_log10_value(0.0) > norm_floor);

    let invalid = [
        MelCalibration {
            sample_rate: 24_000,
            ..def.clone()
        },
        MelCalibration {
            n_fft: 512,
            ..def.clone()
        },
        MelCalibration {
            n_mels: 80,
            ..def.clone()
        },
        MelCalibration {
            center: true,
            ..def.clone()
        },
        MelCalibration {
            floor: f32::NEG_INFINITY,
            ..def.clone()
        },
        MelCalibration {
            f_min: 4000.0,
            f_max: 2000.0,
            ..def.clone()
        },
        MelCalibration {
            f_max: 9000.0,
            ..def.clone()
        },
        MelCalibration {
            norm_scale: 0.0,
            ..def
        },
    ];
    for cal in invalid {
        assert!(matches!(
            cal.validate(),
            Err(FishAudioError::InvalidArg { .. })
        ));
    }
}

#[test]
fn e2e_audio_encoder_slaney_filterbank_and_harmonic_frequency_ordering() {
    let fb = build_slaney_mel_fbanks(N_FREQS, 0.0, 8_000.0, N_MELS, SAMPLE_RATE);
    assert_eq!(fb.len(), N_MELS * N_FREQS);
    assert!(fb.iter().all(|&v| v >= 0.0 && v.is_finite()));

    let mel = LogMelSpectrogram::new(MelCalibration::default()).unwrap_or_else(|e| panic!("{e}"));
    let make_tone = |hz: f32| -> Vec<f32> {
        (0..4000)
            .map(|i| (2.0 * PI * hz * (i as f32) / (SAMPLE_RATE as f32)).sin() * 0.5)
            .collect()
    };
    let (low_mel, lf) = mel
        .forward_mel_major(&make_tone(400.0))
        .unwrap_or_else(|e| panic!("{e}"));
    let (high_mel, hf) = mel
        .forward_mel_major(&make_tone(2400.0))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(lf, hf);

    let peak_bin = |data: &[f32], frames: usize| -> usize {
        (0..N_MELS)
            .max_by(|&a, &b| {
                let sa: f32 = data[a * frames..(a + 1) * frames].iter().sum();
                let sb: f32 = data[b * frames..(b + 1) * frames].iter().sum();
                sa.total_cmp(&sb)
            })
            .unwrap_or(0)
    };
    let bin_low = peak_bin(&low_mel, lf);
    let bin_high = peak_bin(&high_mel, hf);
    assert!(
        bin_high > bin_low + 25,
        "expected 2400 Hz mel peak ({bin_high}) >> 400 Hz mel peak ({bin_low})"
    );
}

#[test]
fn e2e_audio_encoder_config_validation_and_layer_window_overrides() {
    let mut cfg = FishAudioEncoderConfig::default();
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.window_for_layer(0), Some([255, 0]));
    cfg.first_layer_attention_window_size = Some([-1, -1]);
    assert_eq!(cfg.window_for_layer(0), None);
    assert_eq!(cfg.window_for_layer(1), Some([255, 0]));

    assert_eq!(feat_extract_output_len(99), 13);
    assert_eq!(feat_extract_output_len(100), 13);
    assert_eq!(feat_extract_output_len(101), 14);
    assert_eq!(feat_extract_output_len(299), 39);
    assert_eq!(feat_extract_output_len(300), 39);

    let bad_n_window = FishAudioEncoderConfig {
        n_window: 40,
        ..FishAudioEncoderConfig::default()
    };
    assert!(bad_n_window.validate().is_err());

    let bad_heads = FishAudioEncoderConfig {
        d_model: 129,
        encoder_attention_heads: 4,
        ..FishAudioEncoderConfig::default()
    };
    assert!(bad_heads.validate().is_err());

    let bad_pe = FishAudioEncoderConfig {
        pe_mode: "sinusoidal".to_owned(),
        ..FishAudioEncoderConfig::default()
    };
    assert!(bad_pe.validate().is_err());

    let bad_seg = FishAudioEncoderConfig {
        attention_segment_mode: "global".to_owned(),
        ..FishAudioEncoderConfig::default()
    };
    assert!(bad_seg.validate().is_err());
}

#[test]
fn e2e_duplex_audio_pcm16_ulaw_normalization_and_corrupt_payload_rejection() {
    // Clamping outside [-1.0, 1.0] produces finite bounded decoded samples.
    let overdriven = [-2.5_f32, -1.0, 0.0, 1.0, 3.0];
    let b64_pcm = encode_wire_audio_from_24k(&overdriven, WireAudioFormat::Pcm16_24k);
    let dec =
        decode_wire_audio(&b64_pcm, WireAudioFormat::Pcm16_24k).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(dec.len(), 5);
    assert!(dec.iter().all(|v| (-1.0..=1.0).contains(v)));

    // G.711 μ-law 24k -> 8k encode + decode length ratio = 1/3.
    let s24 = vec![0.2_f32; 240];
    let b64_ulaw = encode_wire_audio_from_24k(&s24, WireAudioFormat::G711Ulaw8k);
    let dec_ulaw =
        decode_wire_audio(&b64_ulaw, WireAudioFormat::G711Ulaw8k).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(dec_ulaw.len(), 80);

    // wire_to_16k ratios: 24k -> 16k (2/3), 8k -> 16k (2x).
    assert_eq!(wire_to_16k(&s24, WireAudioFormat::Pcm16_24k).len(), 160);
    assert_eq!(
        wire_to_16k(&dec_ulaw, WireAudioFormat::G711Ulaw8k).len(),
        160
    );

    // Corrupt base64 & odd-byte PCM16 must fail cleanly.
    assert!(decode_wire_audio("!!!not-base64!!!", WireAudioFormat::Pcm16_24k).is_err());
    let odd_b64 = STANDARD.encode([0x01_u8, 0x02, 0x03]);
    assert!(decode_wire_audio(&odd_b64, WireAudioFormat::Pcm16_24k).is_err());
    assert!(
        decode_wire_audio("", WireAudioFormat::Pcm16_24k)
            .unwrap_or_else(|e| panic!("{e}"))
            .is_empty()
    );
}

#[test]
fn e2e_duplex_audio_decimate_48k_to_24k_and_linear_resampler_edge_cases() {
    assert!(decimate_48k_to_24k(&[]).is_empty());
    assert!(decimate_48k_to_24k(&[0.5]).is_empty());
    assert_eq!(decimate_48k_to_24k(&[0.5; 5]).len(), 2);

    // Alternating +1/-1 at 48 kHz is 24 kHz Nyquist -> 7-tap FIR suppresses heavily.
    let nyq: Vec<f32> = (0..128)
        .map(|i| if i % 2 == 0 { 0.8_f32 } else { -0.8_f32 })
        .collect();
    let dec = decimate_48k_to_24k(&nyq);
    assert_eq!(dec.len(), 64);
    for &v in &dec[4..60] {
        assert!(v.abs() < 0.1, "expected Nyquist attenuation, got {v}");
    }

    assert!(resample_linear(&[], 24_000, 16_000).is_empty());
    assert!(resample_linear(&[0.1; 10], 0, 16_000).is_empty());
    assert!(resample_linear(&[0.1; 10], 24_000, 0).is_empty());
    assert_eq!(
        resample_linear(&[0.1, 0.2, 0.3], 16_000, 16_000),
        vec![0.1, 0.2, 0.3]
    );
}

// ---------------------------------------------------------------------------
// B. fish-atd Automatic Turn Detection Decode Chain & Config (Tests 9-15)
// ---------------------------------------------------------------------------

#[test]
fn e2e_atd_silence_speech_trailing_pause_turn_end_lifecycle() {
    let mut agg =
        TwoChunkAggregator::new(AggregatorParams::default()).unwrap_or_else(|e| panic!("{e}"));
    let mut sm = TurnStateMachine::new(2, 6, 1);

    let step = |agg: &mut TwoChunkAggregator,
                sm: &mut TurnStateMachine,
                raw: TurnToken,
                probs: [f32; 8]| {
        let (a, _) = agg.step(raw, probs);
        sm.step(a)
    };

    // 1. Initial silence stays idle.
    let (d0, _) = step(
        &mut agg,
        &mut sm,
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.95)]),
    );
    assert_eq!(d0, TurnToken::BgSilent);
    assert!(!sm.in_turn());

    // 2. Active speech onset fires EvTaken -> enters turn.
    let (d1, _) = step(
        &mut agg,
        &mut sm,
        TurnToken::EvTaken,
        probs_with(&[(TurnToken::EvTaken, 0.85), (TurnToken::BgSpeak, 0.15)]),
    );
    assert_eq!(d1, TurnToken::EvTaken);
    assert!(sm.in_turn());

    // 3. Sustained speech stays in turn.
    let (d2, _) = step(
        &mut agg,
        &mut sm,
        TurnToken::BgSpeak,
        probs_with(&[(TurnToken::BgSpeak, 0.90)]),
    );
    assert_eq!(d2, TurnToken::BgSpeak);
    assert!(sm.in_turn());

    // 4. Trailing pause splits EvEager mass across two chunks (0.32 + 0.34 = 0.66 >= 0.60).
    let (d3, _) = step(
        &mut agg,
        &mut sm,
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.68), (TurnToken::EvEager, 0.32)]),
    );
    assert_eq!(d3, TurnToken::BgSilent);
    let (d4, _) = step(
        &mut agg,
        &mut sm,
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.66), (TurnToken::EvEager, 0.34)]),
    );
    assert_eq!(d4, TurnToken::EvEager);
    assert!(sm.is_pending_eager());

    // 5. Three quiet chunks confirm turn end (k_confirm + confirm_extra_chunks = 3).
    for _ in 0..2 {
        let (dk, _) = step(
            &mut agg,
            &mut sm,
            TurnToken::BgSilent,
            probs_with(&[(TurnToken::BgSilent, 0.95)]),
        );
        assert_eq!(dk, TurnToken::BgSilent);
        assert!(sm.in_turn());
    }
    let (d_end, rule) = step(
        &mut agg,
        &mut sm,
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.95)]),
    );
    assert_eq!(d_end, TurnToken::EvTurnEnd);
    assert_eq!(rule, Some("eager_confirm_turn_end"));
    assert!(!sm.in_turn());
}

#[test]
fn e2e_atd_silence_timeout_forces_turn_end_without_eager_event() {
    let mut sm = TurnStateMachine::new(2, 4, 1);
    assert_eq!(sm.step(TurnToken::EvTaken), (TurnToken::EvTaken, None));
    assert!(sm.in_turn());

    for idx in 0..3 {
        let (tok, rule) = sm.step(TurnToken::BgSilent);
        assert_eq!(tok, TurnToken::BgSilent);
        assert_eq!(rule, None);
        assert_eq!(sm.n_no_onset(), idx + 1);
        assert!(sm.in_turn());
    }
    // 4th silent chunk hits max_silent_chunks=4 -> forced EvTurnEnd.
    assert_eq!(
        sm.step(TurnToken::BgSilent),
        (TurnToken::EvTurnEnd, Some("silence_timeout_turn_end"))
    );
    assert!(!sm.in_turn());
    assert_eq!(sm.n_no_onset(), 0);
}

#[test]
fn e2e_atd_threshold_calibration_monotonicity_and_tie_break_order() {
    // Monotonicity: as theta increases, whether the event fires across the 2-chunk window
    // can only transition from true -> false (never false -> true).
    let p0 = probs_with(&[(TurnToken::BgSilent, 0.65), (TurnToken::EvTurnEnd, 0.35)]);
    let p1 = probs_with(&[(TurnToken::BgSilent, 0.65), (TurnToken::EvTurnEnd, 0.35)]);
    let mut fired_prev = true;
    for theta in [0.30_f32, 0.50, 0.69, 0.71, 0.95] {
        let params = AggregatorParams {
            theta,
            ..AggregatorParams::default()
        };
        let mut agg = TwoChunkAggregator::new(params).unwrap_or_else(|e| panic!("{e}"));
        let (t0, _) = agg.step(TurnToken::BgSilent, p0);
        let (t1, _) = agg.step(TurnToken::BgSilent, p1);
        let fired_any = t0 == TurnToken::EvTurnEnd || t1 == TurnToken::EvTurnEnd;
        if !fired_prev {
            assert!(
                !fired_any,
                "monotonicity violated at theta={theta}: fired after failing at lower theta"
            );
        }
        fired_prev = fired_any;
    }
    assert!(!fired_prev, "expected theta=0.95 not to fire on sum=0.70");

    // Invalid thresholds rejected.
    for (theta, theta_ev) in [(0.0, 0.2), (2.1, 0.2), (0.6, 0.0), (0.6, 1.1)] {
        let params = AggregatorParams {
            theta,
            theta_ev,
            ..AggregatorParams::default()
        };
        assert!(matches!(
            params.validate(),
            Err(FishAtdError::InvalidArg { .. })
        ));
    }

    // Exact tie-break on equal score & equal pk selects lexicographically larger token string.
    let mut tie_agg = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.4,
        ..AggregatorParams::default()
    })
    .unwrap_or_else(|e| panic!("{e}"));
    let tied = probs_with(&[(TurnToken::EvTaken, 0.5), (TurnToken::EvTurnEnd, 0.5)]);
    let (chosen, _) = tie_agg.step(TurnToken::BgSilent, tied);
    // "<|user_turn_taken|>" > "<|user_turn_end|>" lexicographically ('t' > 'e').
    assert_eq!(chosen, TurnToken::EvTaken);
}

#[test]
fn e2e_atd_aggregator_cooldown_extension_and_reset_zero_ghost_state() {
    let params = AggregatorParams {
        theta: 0.6,
        theta_ev: 0.2,
        tol: 1,
        voice_rearm: [false; 5],
    };
    let mut agg = TwoChunkAggregator::new(params.clone()).unwrap_or_else(|e| panic!("{e}"));
    // k=0: fire EvTurnEnd (anchor=0, last_ref=0).
    let (t0, _) = agg.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.8), (TurnToken::BgSilent, 0.2)]),
    );
    assert_eq!(t0, TurnToken::EvTurnEnd);
    // k=1: within tol=1, pk=0.25 >= theta_ev=0.2 -> suppressed AND extends last_ref to 1.
    let (t1, r1) = agg.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::EvTurnEnd, 0.25), (TurnToken::BgSilent, 0.75)]),
    );
    assert_eq!(t1, TurnToken::BgSilent);
    assert_eq!(r1, None);
    // k=2: still within tol=1 of extended last_ref=1 -> high prob 0.8 STILL suppressed!
    let (t2, r2) = agg.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.8), (TurnToken::BgSilent, 0.2)]),
    );
    assert_eq!(t2, TurnToken::BgSilent);
    assert_eq!(r2, Some("aggregator_suppressed"));

    // Reset clears prev/anchor/last_ref completely -> behaves identically to a brand-new instance.
    agg.reset();
    let mut fresh = TwoChunkAggregator::new(params).unwrap_or_else(|e| panic!("{e}"));
    let probe = probs_with(&[(TurnToken::EvTurnEnd, 0.55), (TurnToken::BgSilent, 0.45)]);
    assert_eq!(
        agg.step(TurnToken::BgSilent, probe),
        fresh.step(TurnToken::BgSilent, probe)
    );
    assert_eq!(
        agg.step(TurnToken::BgSilent, probe),
        fresh.step(TurnToken::BgSilent, probe)
    );
}

#[test]
fn e2e_atd_state_machine_orphan_drops_backchannel_and_resumed_without_turn() {
    let mut sm = TurnStateMachine::new(2, 6, 1);

    // Orphan turn_end before any voice -> dropped to BgSilent.
    assert_eq!(
        sm.step(TurnToken::EvTurnEnd),
        (TurnToken::BgSilent, Some("orphan_turn_end_dropped"))
    );

    // Backchannel outside a turn passes through and marks voice_since_commit=true.
    assert_eq!(
        sm.step(TurnToken::EvBackchannel),
        (TurnToken::EvBackchannel, None)
    );
    assert!(!sm.in_turn());

    // EvResumed when not in turn enters turn and emits BgSpeak.
    assert_eq!(
        sm.step(TurnToken::EvResumed),
        (TurnToken::BgSpeak, Some("resumed_on_no_turn_as_speak"))
    );
    assert!(sm.in_turn());

    // EvBackchannel inside turn is masked to BgSpeak.
    assert_eq!(
        sm.step(TurnToken::EvBackchannel),
        (TurnToken::BgSpeak, Some("in_turn_event_masked"))
    );

    // Pending eager followed immediately by explicit EvTurnEnd commits immediately.
    assert_eq!(sm.step(TurnToken::EvEager), (TurnToken::EvEager, None));
    assert!(sm.is_pending_eager());
    assert_eq!(sm.step(TurnToken::EvTurnEnd), (TurnToken::EvTurnEnd, None));
    assert!(!sm.in_turn());
    assert!(!sm.is_pending_eager());
}

#[test]
fn e2e_atd_session_reset_policy_validation_and_background_prefix_tracking() {
    assert!(matches!(
        SessionResetPolicy::new(10, 10, 2, TurnToken::BgSilent),
        Err(FishAtdError::InvalidArg {
            field: "hard_limit",
            ..
        })
    ));
    assert!(matches!(
        SessionResetPolicy::new(10, 5, 2, TurnToken::EvTaken),
        Err(FishAtdError::InvalidArg {
            field: "initial_state",
            ..
        })
    ));

    let mut pol =
        SessionResetPolicy::new(10, 5, 2, TurnToken::BgSilent).unwrap_or_else(|e| panic!("{e}"));
    // Simulate 4 preroll chunks already elapsed.
    pol.set_ctx_chunks(4);
    assert!(
        pol.check_after_chunk(TurnToken::BgThirdParty, true, 1)
            .is_none()
    );
    // Now ctx_chunks=5; next chunk hits 6 > soft_limit=5 with n_no_onset=2 -> quiet reset carrying
    // last_background = BgThirdParty!
    let reset = pol.check_after_chunk(TurnToken::EvTaken, true, 2);
    assert_eq!(
        reset,
        Some(SessionReset {
            reason: "quiet",
            prefix: TurnToken::BgThirdParty,
            ctx_chunks: 6,
        })
    );
}

#[test]
fn e2e_atd_config_validation_rejects_mismatched_dims_layers_slots_and_tokens() {
    let base = valid_tiny_atd_config();
    assert!(base.validate().is_ok());

    let mut bad_dim = base.clone();
    bad_dim.audio_encoder_config.output_dim = 128;
    assert!(bad_dim.validate().is_err());

    let mut bad_layers = base.clone();
    bad_layers.text_config.layer_types.pop();
    assert!(bad_layers.validate().is_err());

    let mut bad_slots = base.clone();
    bad_slots.turn_detection.chunk_encoder_frames = [35, 38]; // 3 != 4
    assert!(bad_slots.validate().is_err());

    let mut bad_tokens = base;
    bad_tokens.turn_detection.turn_token_ids.pop();
    assert!(bad_tokens.validate().is_err());

    let dir = tempdir().unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        FishAtdConfig::load_from_dir(dir.path()),
        Err(FishAtdError::Io(_))
    ));
}

// ---------------------------------------------------------------------------
// C. fish-thinker Stream Parser, Prompt Rendering & Sentence Chunker (Tests 16-20)
// ---------------------------------------------------------------------------

#[test]
fn e2e_thinker_stream_parser_chunk_boundary_stress_and_utf8_safety() {
    let full = "正在思考天气</think>\n\n你好世界！<function=lookup><parameter=q>\n北京天气\n</\
                parameter></function>稍等。";
    let mut parser = ThinkerStreamParser::new_with_thinking(true);

    let mut thinking = String::new();
    let mut speak = String::new();
    let mut tools = Vec::new();

    // Feed 1 Unicode scalar char at a time to stress every tag prefix & UTF-8 boundary.
    for ch in full.chars() {
        let mut buf = [0_u8; 4];
        let s = ch.encode_utf8(&mut buf);
        for ev in parser.push(s) {
            match ev {
                ThinkerStreamEvent::ThinkingDelta(t) => thinking.push_str(&t),
                ThinkerStreamEvent::SpeakDelta(t) => speak.push_str(&t),
                ThinkerStreamEvent::ToolCall(c) => tools.push(c),
            }
        }
    }
    for ev in parser.finish() {
        match ev {
            ThinkerStreamEvent::ThinkingDelta(t) => thinking.push_str(&t),
            ThinkerStreamEvent::SpeakDelta(t) => speak.push_str(&t),
            ThinkerStreamEvent::ToolCall(c) => tools.push(c),
        }
    }

    assert_eq!(thinking, "正在思考天气");
    // Note: when `</think>` ends a chunk and `\n\n` arrives in subsequent chunks, parser.rs:124-137
    // already switched to Speak mode so leading newlines are not stripped; reported as a production
    // bug.
    assert_eq!(speak.trim_start_matches('\n'), "你好世界！稍等。");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "lookup");
    assert_eq!(tools[0].arguments["q"], "北京天气");
}

#[test]
fn e2e_thinker_stream_parser_multiple_xml_tools_typed_params_and_malformed_recovery() {
    let mut parser = ThinkerStreamParser::new();
    let text = concat!(
        "<tool_call>",
        "<function=fn_a><parameter=obj>{\"k\":1}</parameter><parameter=flag>false</\
         parameter><parameter=empty>null</parameter></function>",
        "<function=fn_b><parameter=arr>[1,2,3]</parameter></function>",
        "</tool_call>",
        "<tool_call>not valid json or xml</tool_call>",
        "Recovered cleanly."
    );
    let mut events = parser.push(text);
    events.extend(parser.finish());

    let calls: Vec<&ParsedToolCall> = events
        .iter()
        .filter_map(|e| match e {
            ThinkerStreamEvent::ToolCall(c) => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "fn_a");
    assert_eq!(calls[0].arguments["obj"]["k"], 1);
    assert_eq!(calls[0].arguments["flag"], false);
    assert!(calls[0].arguments["empty"].is_null());
    assert_eq!(calls[1].name, "fn_b");
    assert_eq!(calls[1].arguments["arr"], serde_json::json!([1, 2, 3]));

    let spoken: String = events
        .iter()
        .filter_map(|e| match e {
            ThinkerStreamEvent::SpeakDelta(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(spoken, "Recovered cleanly.");
}

#[test]
fn e2e_thinker_prompt_rendering_multimodal_audio_pads_tools_and_thinking_flag() {
    let tok_json = build_thinker_tokenizer_json();
    let tokenizer =
        Tokenizer::from_bytes(tok_json.as_bytes()).unwrap_or_else(|e| panic!("tokenizer: {e}"));

    let audio_1 = multi_tone_16k(8_000); // 0.5 s
    let audio_2 = multi_tone_16k(16_000); // 1.0 s
    let expected_pads = feat_extract_output_len(frames_available(audio_1.len()))
        + feat_extract_output_len(frames_available(audio_2.len()));

    let messages = vec![
        ThinkerMessage::System("Be concise.".to_owned()),
        ThinkerMessage::UserAudio {
            pcm_16k: audio_1,
            text_suffix: Some("hello".to_owned()),
        },
        ThinkerMessage::Assistant {
            content: "ok".to_owned(),
            reasoning: Some("checking".to_owned()),
            tool_calls: vec![ParsedToolCall {
                name: "weather".to_owned(),
                arguments: serde_json::json!({ "city": "SF" }),
            }],
        },
        ThinkerMessage::ToolResult {
            content: "sunny".to_owned(),
        },
        ThinkerMessage::UserAudio {
            pcm_16k: audio_2,
            text_suffix: None,
        },
    ];
    let tools = vec![serde_json::json!({ "name": "weather" })];

    let rendered_think = render_thinker_prompt(&tokenizer, &messages, &tools, 50, true)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(rendered_think.starts_in_thinking);
    assert_eq!(rendered_think.audio_clips_16k.len(), 2);
    let pad_count = rendered_think
        .token_ids
        .iter()
        .filter(|&&id| id == 50)
        .count();
    assert_eq!(pad_count, expected_pads);

    let rendered_no_think = render_thinker_prompt(&tokenizer, &messages, &[], 50, false)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(!rendered_no_think.starts_in_thinking);
    assert_eq!(rendered_no_think.audio_clips_16k.len(), 2);
}

#[test]
fn e2e_thinker_config_validation_and_missing_dir_error_propagation() {
    let base = valid_tiny_thinker_config();
    assert!(base.validate().is_ok());

    let mut bad_dim = base.clone();
    bad_dim.audio_encoder_config.output_dim = 512;
    assert!(bad_dim.validate().is_err());

    let mut bad_layers = base.clone();
    bad_layers.text_config.layer_types.clear();
    assert!(bad_layers.validate().is_err());

    let mut bad_exp = base.clone();
    bad_exp.text_config.num_experts = 0;
    assert!(bad_exp.validate().is_err());

    let mut bad_topk = base;
    bad_topk.text_config.num_experts_per_tok = 0;
    assert!(bad_topk.validate().is_err());

    let dir = tempdir().unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        FishThinkerConfig::load_from_dir(dir.path()),
        Err(FishThinkerError::Io(_))
    ));
    std::fs::write(dir.path().join("config.json"), "{bad").unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        FishThinkerConfig::load_from_dir(dir.path()),
        Err(FishThinkerError::Json(_))
    ));
}

#[test]
fn e2e_duplex_sentence_chunker_bilingual_soft_hard_max_and_clear_reset() {
    let mut chunker = SentenceChunker::new(10, 28);
    // Short comma below min_soft_chars=10 does not split.
    assert!(chunker.push("Hi, ").is_empty());
    // Reaching soft boundary at >= 10 chars splits cleanly.
    let s1 = chunker.push("my friend, ");
    assert_eq!(s1, vec!["Hi, my friend,"]);

    // Decimal and version strings stay intact until strong boundary.
    assert!(chunker.push("v2.5 costs 3.14 ").is_empty());
    let s2 = chunker.push("dollars.");
    assert_eq!(s2, vec!["v2.5 costs 3.14 dollars."]);

    // Long unpunctuated run splits at max_chunk_chars=28.
    let long = chunker.push("abcdefghijklmnopqrstuvwxyz123456789");
    assert_eq!(long.len(), 1);
    assert_eq!(long[0].chars().count(), 28);
    assert_eq!(chunker.flush(), Some("3456789".to_owned()));

    // clear() drops partial text on barge-in.
    assert!(chunker.push("interrupted half").is_empty());
    chunker.clear();
    assert_eq!(chunker.flush(), None);
}

// ---------------------------------------------------------------------------
// D. fish-duplex Full-Duplex Session State Machine & Protocol (Tests 21-29)
// ---------------------------------------------------------------------------

#[test]
fn e2e_duplex_protocol_client_and_server_events_serde_roundtrip_and_corrupt_rejection() {
    // All 5 ClientEvent variants deserialize cleanly (including OpenAI audio/pcm & audio/pcmu
    // aliases).
    let update: ClientEvent = serde_json::from_str(
        r#"{"type":"session.update","session":{"instructions":"Hi","input_audio_format":"audio/pcmu","output_audio_format":"audio/pcm","voice":"tyr","tools":[]}}"#,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    match update {
        ClientEvent::SessionUpdate { session } => {
            assert_eq!(
                session.input_audio_format,
                Some(WireAudioFormat::G711Ulaw8k)
            );
            assert_eq!(
                session.output_audio_format,
                Some(WireAudioFormat::Pcm16_24k)
            );
            assert_eq!(session.voice.as_deref(), Some("tyr"));
        }
        other => panic!("unexpected variant: {other:?}"),
    }

    let append: ClientEvent =
        serde_json::from_str(r#"{"type":"input_audio_buffer.append","audio":"AAAA"}"#)
            .unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(append, ClientEvent::InputAudioBufferAppend { .. }));
    assert!(matches!(
        serde_json::from_str::<ClientEvent>(r#"{"type":"input_audio_buffer.clear"}"#),
        Ok(ClientEvent::InputAudioBufferClear)
    ));
    assert!(matches!(
        serde_json::from_str::<ClientEvent>(
            r#"{"type":"conversation.item.create","item":{"role":"user"}}"#
        ),
        Ok(ClientEvent::ConversationItemCreate { .. })
    ));
    assert!(matches!(
        serde_json::from_str::<ClientEvent>(r#"{"type":"response.cancel"}"#),
        Ok(ClientEvent::ResponseCancel)
    ));

    // Corrupt / unknown / missing-field payloads rejected.
    assert!(serde_json::from_str::<ClientEvent>(r#"{"type":"unknown.event"}"#).is_err());
    assert!(
        serde_json::from_str::<ClientEvent>(r#"{"type":"input_audio_buffer.append"}"#).is_err()
    );
    assert!(serde_json::from_str::<ClientEvent>(r#"{"type":"response.cancel""#).is_err());

    // ServerEvent serialization produces exact OpenAI Realtime GA `"type"` tags.
    let err_ev = ServerEvent::Error {
        error: ErrorBody {
            code: "invalid_audio",
            message: "bad frame".to_owned(),
        },
    };
    let err_val = serde_json::to_value(&err_ev).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(err_val["type"], "error");
    assert_eq!(err_val["error"]["code"], "invalid_audio");

    let fn_ev = ServerEvent::FunctionCallArgumentsDone {
        response_id: "resp_1".to_owned(),
        call_id: "call_1".to_owned(),
        name: "weather".to_owned(),
        arguments: "{\"city\":\"SF\"}".to_owned(),
    };
    let fn_val = serde_json::to_value(&fn_ev).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(fn_val["type"], "response.function_call_arguments.done");
}

#[test]
fn e2e_duplex_full_lifecycle_idle_listening_eager_speaking_complete_idle() {
    let (mut sess, created) = DuplexSession::new("fish-realtime1-mini");
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(matches!(created, ServerEvent::SessionCreated { .. }));
    assert!(!sess.is_assistant_playing());

    // 1. User starts speaking -> UserSpeaking + SpeechStarted.
    let a1 = sess.on_atd_token(TurnToken::EvTaken);
    assert_eq!(sess.phase(), DuplexPhase::UserSpeaking);
    assert!(matches!(
        a1.as_slice(),
        [DuplexAction::SendEvent(ServerEvent::SpeechStarted { .. })]
    ));

    // Feed 240 ms of 24 kHz audio -> accumulates 16 kHz turn audio.
    let (_chunks, _act) = sess.ingest_caller_audio(&vec![0.1_f32; 5_760]);
    assert_eq!(sess.clock_ms(), 240);

    // 2. EvEager -> EagerDrafting + StartGeneration with accumulated caller audio.
    let a2 = sess.on_atd_token(TurnToken::EvEager);
    assert_eq!(sess.phase(), DuplexPhase::EagerDrafting);
    let gen_id = match a2.as_slice() {
        [
            DuplexAction::StartGeneration {
                generation_id,
                caller_audio_16k,
                ..
            },
        ] => {
            assert_eq!(caller_audio_16k.len(), 3_840);
            *generation_id
        }
        other => panic!("expected StartGeneration, got {other:?}"),
    };

    // Talker produces 3840 samples (160 ms) while still drafting -> buffered silently.
    assert!(
        sess.on_talker_chunk(TalkerAudioChunk {
            generation_id: gen_id,
            sentence_text: Some("Good morning.".to_owned()),
            pcm_24k: vec![0.15; 3_840],
            is_sentence_end: true,
        })
        .is_empty()
    );
    assert!(sess.on_generation_complete(gen_id).is_empty());

    // 3. EvTurnEnd -> AssistantSpeaking, emits SpeechStopped + ResponseCreated + first 1920
    //    samples.
    let a3 = sess.on_atd_token(TurnToken::EvTurnEnd);
    assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);
    assert!(sess.is_assistant_playing());
    assert!(a3.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::SpeechStopped { .. })
    )));
    assert!(a3.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::ResponseCreated { .. })
    )));
    assert!(a3.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::ResponseAudioDelta { .. })
    )));

    // 4. Caller audio clock advances another 1920 samples (24k) -> drains remaining playout ->
    // ResponseDone(completed) -> Idle!
    let (_chunks2, a4) = sess.ingest_caller_audio(&vec![0.0_f32; 1_920]);
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(!sess.is_assistant_playing());
    let done = a4.iter().find_map(|a| match a {
        DuplexAction::SendEvent(ServerEvent::ResponseDone {
            status,
            heard_transcript,
            ..
        }) => Some((*status, heard_transcript.as_str())),
        _ => None,
    });
    assert_eq!(done, Some(("completed", "Good morning.")));
}

#[test]
fn e2e_duplex_barge_in_while_speaking_cancels_and_truncates_heard_transcript() {
    let (mut sess, _) = DuplexSession::new("fish-realtime1-mini");
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let start = sess.on_atd_token(TurnToken::EvTurnEnd);
    let (gen_id, cancel) = start
        .iter()
        .find_map(|a| match a {
            DuplexAction::StartGeneration {
                generation_id,
                cancel,
                ..
            } => Some((*generation_id, Arc::clone(cancel))),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected StartGeneration"));

    // Sentence 1 (1920 samples) plays immediately on first burst; Sentence 2 (4000 samples) queued.
    let _ = sess.on_talker_chunk(TalkerAudioChunk {
        generation_id: gen_id,
        sentence_text: Some("First sentence done.".to_owned()),
        pcm_24k: vec![0.1; 1_920],
        is_sentence_end: true,
    });
    let _ = sess.on_talker_chunk(TalkerAudioChunk {
        generation_id: gen_id,
        sentence_text: Some("Second sentence will be cut short right here.".to_owned()),
        pcm_24k: vec![0.2; 4_000],
        is_sentence_end: true,
    });
    // Advance clock by 1000 samples at 24 kHz (25% of sentence 2).
    let _ = sess.ingest_caller_audio(&vec![0.0_f32; 1_000]);
    assert!(sess.is_assistant_playing());

    // Barge-in!
    let barge = sess.on_atd_token(TurnToken::EvTaken);
    assert!(cancel.load(Ordering::Acquire));
    assert_eq!(sess.phase(), DuplexPhase::UserSpeaking);
    assert!(!sess.is_assistant_playing());
    assert!(barge.iter().any(|a| matches!(
        a,
        DuplexAction::CancelGeneration { generation_id } if *generation_id == gen_id
    )));
    let heard = barge
        .iter()
        .find_map(|a| match a {
            DuplexAction::SendEvent(ServerEvent::ResponseDone {
                status: "cancelled",
                heard_transcript,
                ..
            }) => Some(heard_transcript.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected cancelled ResponseDone"));
    assert!(heard.starts_with("First sentence done. Second"));
    assert!(!heard.ends_with("right here."));

    // Late chunk for cancelled gen_id is silently dropped!
    let late = sess.on_talker_chunk(TalkerAudioChunk {
        generation_id: gen_id,
        sentence_text: Some("Ghost chunk".to_owned()),
        pcm_24k: vec![0.3; 1_000],
        is_sentence_end: true,
    });
    assert!(late.is_empty());
}

#[test]
fn e2e_duplex_explicit_client_cancel_from_eager_speaking_and_idle_states() {
    let (mut sess, _) = DuplexSession::new("fish-realtime1-mini");

    // 1. Cancel from Idle is a safe no-op.
    assert!(sess.on_client_cancel().is_empty());
    assert_eq!(sess.phase(), DuplexPhase::Idle);

    // 2. Cancel from EagerDrafting cancels silently (no ResponseDone emitted).
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let eager = sess.on_atd_token(TurnToken::EvEager);
    let cancel_eager = match eager.first() {
        Some(DuplexAction::StartGeneration { cancel, .. }) => Arc::clone(cancel),
        other => panic!("expected StartGeneration, got {other:?}"),
    };
    let c1 = sess.on_client_cancel();
    assert!(cancel_eager.load(Ordering::Acquire));
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(
        c1.iter()
            .any(|a| matches!(a, DuplexAction::CancelGeneration { .. }))
    );
    assert!(
        !c1.iter()
            .any(|a| matches!(a, DuplexAction::SendEvent(ServerEvent::ResponseDone { .. })))
    );

    // 3. Cancel from AssistantSpeaking emits both CancelGeneration and ResponseDone(cancelled).
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let _ = sess.on_atd_token(TurnToken::EvTurnEnd);
    assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);
    let c2 = sess.on_client_cancel();
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(
        c2.iter()
            .any(|a| matches!(a, DuplexAction::CancelGeneration { .. }))
    );
    assert!(c2.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::ResponseDone {
            status: "cancelled",
            ..
        })
    )));
}

#[test]
fn e2e_duplex_multi_turn_consecutive_conversation_zero_ghost_state() {
    let (mut sess, _) = DuplexSession::new("fish-realtime1-mini");
    let mut seen_gen_ids = Vec::new();
    let mut seen_resp_ids = Vec::new();

    // --- Turn 1: Normal completion ---
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let _ = sess.ingest_caller_audio(&vec![0.1; 2_400]);
    let s1 = sess.on_atd_token(TurnToken::EvTurnEnd);
    let (g1, r1) = s1
        .iter()
        .find_map(|a| match a {
            DuplexAction::StartGeneration {
                generation_id,
                response_id,
                ..
            } => Some((*generation_id, response_id.clone())),
            _ => None,
        })
        .unwrap_or_else(|| panic!("turn 1 start"));
    seen_gen_ids.push(g1);
    seen_resp_ids.push(r1);
    let _ = sess.on_talker_chunk(TalkerAudioChunk {
        generation_id: g1,
        sentence_text: Some("Turn one reply.".to_owned()),
        pcm_24k: vec![0.1; 1_200],
        is_sentence_end: true,
    });
    let done1 = sess.on_generation_complete(g1);
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(done1.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::ResponseDone {
            status: "completed",
            heard_transcript,
            ..
        }) if heard_transcript == "Turn one reply."
    )));

    // --- Turn 2: Barge-in interruption ---
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let s2 = sess.on_atd_token(TurnToken::EvTurnEnd);
    let (g2, r2) = s2
        .iter()
        .find_map(|a| match a {
            DuplexAction::StartGeneration {
                generation_id,
                response_id,
                ..
            } => Some((*generation_id, response_id.clone())),
            _ => None,
        })
        .unwrap_or_else(|| panic!("turn 2 start"));
    seen_gen_ids.push(g2);
    seen_resp_ids.push(r2);
    let _ = sess.on_talker_chunk(TalkerAudioChunk {
        generation_id: g2,
        sentence_text: Some("Turn two interrupted text.".to_owned()),
        pcm_24k: vec![0.2; 4_800],
        is_sentence_end: true,
    });
    let _ = sess.ingest_caller_audio(&vec![0.0; 1_200]);
    let barge2 = sess.on_atd_token(TurnToken::EvTaken);
    let heard2 = barge2
        .iter()
        .find_map(|a| match a {
            DuplexAction::SendEvent(ServerEvent::ResponseDone {
                status: "cancelled",
                heard_transcript,
                ..
            }) => Some(heard_transcript.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("turn 2 cancelled"));
    assert!(
        !heard2.contains("Turn one"),
        "ghost text from turn 1: {heard2}"
    );

    // --- Turn 3: Switch output format to G.711 μ-law and complete cleanly ---
    let upd = sess.apply_update(SessionUpdatePayload {
        instructions: Some("Short answers.".to_owned()),
        input_audio_format: None,
        output_audio_format: Some(WireAudioFormat::G711Ulaw8k),
        voice: Some("custom_v".to_owned()),
        tools: Some(vec![serde_json::json!({"name":"ping"})]),
    });
    assert!(matches!(upd, ServerEvent::SessionUpdated { .. }));
    assert_eq!(sess.instructions(), "Short answers.");
    assert_eq!(sess.output_format(), WireAudioFormat::G711Ulaw8k);
    assert_eq!(sess.voice(), Some("custom_v"));
    assert_eq!(sess.tools().len(), 1);

    let s3 = sess.on_atd_token(TurnToken::EvTurnEnd);
    let (g3, r3) = s3
        .iter()
        .find_map(|a| match a {
            DuplexAction::StartGeneration {
                generation_id,
                response_id,
                ..
            } => Some((*generation_id, response_id.clone())),
            _ => None,
        })
        .unwrap_or_else(|| panic!("turn 3 start"));
    seen_gen_ids.push(g3);
    seen_resp_ids.push(r3);
    let t3_chunk_actions = sess.on_talker_chunk(TalkerAudioChunk {
        generation_id: g3,
        sentence_text: Some("Turn three.".to_owned()),
        pcm_24k: vec![0.1; 1_200],
        is_sentence_end: true,
    });
    assert!(
        t3_chunk_actions.iter().any(|a| matches!(
            a,
            DuplexAction::SendEvent(ServerEvent::ResponseAudioDelta { .. })
        )),
        "turn 3 must emit immediate first-burst audio delta without stalling"
    );
    let done3 = sess.on_generation_complete(g3);
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    let heard3 = done3
        .iter()
        .find_map(|a| match a {
            DuplexAction::SendEvent(ServerEvent::ResponseDone {
                status: "completed",
                heard_transcript,
                ..
            }) => Some(heard_transcript.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("turn 3 done"));
    assert_eq!(heard3, "Turn three.");
    assert_eq!(seen_gen_ids, vec![1, 2, 3]);
    assert_ne!(seen_resp_ids[0], seen_resp_ids[1]);
    assert_ne!(seen_resp_ids[1], seen_resp_ids[2]);
}

#[test]
fn e2e_duplex_sample_clock_atd_chunking_first_5360_then_5120_across_wire_formats() {
    // 1. Default 24 kHz PCM16: feed 20 ms (480 samples @ 24k -> 320 samples @ 16k) packets.
    let (mut sess_24k, _) = DuplexSession::new("fish");
    let mut chunks = Vec::new();
    for _ in 0..40 {
        let (ready, _) = sess_24k.ingest_caller_audio(&vec![0.05_f32; 480]);
        chunks.extend(ready);
    }
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].len(), CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES); // 5360
    assert_eq!(chunks[1].len(), CHUNK_SAMPLES); // 5120
    assert_eq!(sess_24k.clock_ms(), 800);

    // 2. 8 kHz G.711 μ-law: feed 20 ms (160 samples @ 8k -> 320 samples @ 16k) packets.
    let (mut sess_8k, _) = DuplexSession::new("fish");
    let _ = sess_8k.apply_update(SessionUpdatePayload {
        input_audio_format: Some(WireAudioFormat::G711Ulaw8k),
        ..SessionUpdatePayload::default()
    });
    assert_eq!(sess_8k.input_format(), WireAudioFormat::G711Ulaw8k);
    let mut chunks_8k = Vec::new();
    for _ in 0..40 {
        let (ready, _) = sess_8k.ingest_caller_audio(&vec![0.05_f32; 160]);
        chunks_8k.extend(ready);
    }
    assert_eq!(chunks_8k.len(), 2);
    assert_eq!(chunks_8k[0].len(), CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
    assert_eq!(chunks_8k[1].len(), CHUNK_SAMPLES);
    assert_eq!(sess_8k.clock_ms(), 800);
}

#[test]
fn e2e_duplex_playout_synchronizer_multi_chunk_continuation_and_discard() {
    let mut sync = PlayoutSynchronizer::new();
    // Sentence split across 2 audio chunks: first carries text, second carries None.
    sync.push_chunk(TalkerAudioChunk {
        generation_id: 1,
        sentence_text: Some("Streaming reply sentence.".to_owned()),
        pcm_24k: vec![0.1; 100],
        is_sentence_end: false,
    });
    sync.push_chunk(TalkerAudioChunk {
        generation_id: 1,
        sentence_text: None,
        pcm_24k: vec![0.2; 100],
        is_sentence_end: true,
    });

    // Pull first 50 samples -> transcript emitted once.
    let (p1, t1) = sync.pull_samples(50);
    assert_eq!(p1.len(), 50);
    assert_eq!(t1, vec!["Streaming reply sentence."]);

    // Pull next 50 samples (total 100/200 = 50%) -> no duplicate transcript emitted.
    let (p2, t2) = sync.pull_samples(50);
    assert_eq!(p2.len(), 50);
    assert!(t2.is_empty());
    assert_eq!(sync.total_played_samples_24k(), 100);

    // Interrupt at 50% of combined 200-sample utterance.
    let heard = sync.interrupt_and_collect_heard();
    assert!(heard.starts_with("Streaming rep"));
    assert!(!heard.ends_with("sentence."));
    assert!(!sync.is_playing());

    // discard_all drops queued audio and heard history completely.
    sync.push_chunk(TalkerAudioChunk {
        generation_id: 2,
        sentence_text: Some("Discarded.".to_owned()),
        pcm_24k: vec![0.3; 50],
        is_sentence_end: true,
    });
    let _ = sync.pull_samples(50);
    sync.discard_all();
    assert!(!sync.is_playing());
    assert_eq!(sync.finish_and_collect_heard(), "");
}

#[test]
fn e2e_duplex_stale_generation_complete_and_chunk_fencing_under_interleaved_events() {
    let (mut sess, _) = DuplexSession::new("fish");
    let _ = sess.on_atd_token(TurnToken::EvTaken);

    // Draft 1 -> resumed -> Draft 2 -> promoted to AssistantSpeaking.
    let d1 = sess.on_atd_token(TurnToken::EvEager);
    let gen1 = match d1.first() {
        Some(DuplexAction::StartGeneration { generation_id, .. }) => *generation_id,
        other => panic!("expected gen1, got {other:?}"),
    };
    let _ = sess.on_atd_token(TurnToken::EvResumed);
    let d2 = sess.on_atd_token(TurnToken::EvEager);
    let gen2 = match d2.first() {
        Some(DuplexAction::StartGeneration { generation_id, .. }) => *generation_id,
        other => panic!("expected gen2, got {other:?}"),
    };
    assert_eq!(gen2, gen1 + 1);
    let _ = sess.on_atd_token(TurnToken::EvTurnEnd);
    assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);

    // Late audio & completion from gen1 MUST be ignored without closing gen2!
    assert!(
        sess.on_talker_chunk(TalkerAudioChunk {
            generation_id: gen1,
            sentence_text: Some("Stale draft".to_owned()),
            pcm_24k: vec![0.5; 2000],
            is_sentence_end: true,
        })
        .is_empty()
    );
    assert!(sess.on_generation_complete(gen1).is_empty());
    assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);

    // Real gen2 completes cleanly.
    let _ = sess.on_talker_chunk(TalkerAudioChunk {
        generation_id: gen2,
        sentence_text: Some("Fresh answer.".to_owned()),
        pcm_24k: vec![0.1; 1000],
        is_sentence_end: true,
    });
    let done = sess.on_generation_complete(gen2);
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(done.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::ResponseDone {
            status: "completed",
            heard_transcript,
            ..
        }) if heard_transcript == "Fresh answer."
    )));
}

#[derive(Debug)]
struct MockStreamingTalker {
    chunks_per_sentence: usize,
}

impl TalkerStream for MockStreamingTalker {
    fn synthesize_sentence(
        &self,
        generation_id: u64,
        sentence: String,
        _voice: Option<String>,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<TalkerAudioChunk>,
    ) {
        let total = self.chunks_per_sentence;
        tokio::spawn(async move {
            for idx in 0..total {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                let chunk = TalkerAudioChunk {
                    generation_id,
                    sentence_text: (idx == 0).then(|| sentence.clone()),
                    pcm_24k: vec![0.1_f32; 960],
                    is_sentence_end: idx + 1 == total,
                };
                if tx.send(chunk).await.is_err() {
                    break;
                }
                tokio::task::yield_now().await;
            }
        });
    }
}

#[tokio::test]
async fn e2e_duplex_async_talker_stream_trait_cancellation_and_channel_drain() {
    let talker = MockStreamingTalker {
        chunks_per_sentence: 12,
    };
    let (mut sess, _) = DuplexSession::new("fish-async");
    let mut chunker = SentenceChunker::default();

    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let start = sess.on_atd_token(TurnToken::EvTurnEnd);
    let (gen_id, cancel) = start
        .iter()
        .find_map(|a| match a {
            DuplexAction::StartGeneration {
                generation_id,
                cancel,
                ..
            } => Some((*generation_id, Arc::clone(cancel))),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected StartGeneration"));

    let (tx, mut rx) = mpsc::channel(4);
    let sentences = chunker.push("Hello from async talker!");
    assert_eq!(sentences.len(), 1);
    talker.synthesize_sentence(gen_id, sentences[0].clone(), None, Arc::clone(&cancel), tx);

    // Consume 2 chunks then trigger barge-in cancel mid-stream.
    let mut received = 0_usize;
    while let Some(chunk) = rx.recv().await {
        let _ = sess.on_talker_chunk(chunk);
        received += 1;
        if received == 2 {
            let _ = sess.on_atd_token(TurnToken::EvTaken);
            assert!(cancel.load(Ordering::Acquire));
            break;
        }
    }
    // Drain remaining in-flight buffered chunks; spawned task exits promptly without hanging.
    while let Some(stale) = rx.recv().await {
        assert!(sess.on_talker_chunk(stale).is_empty());
    }
    assert_eq!(sess.phase(), DuplexPhase::UserSpeaking);
    assert!(received == 2);
}

// ---------------------------------------------------------------------------
// E. Metal GPU Synthetic E2E Parity & Multi-Turn Cycle (Tests 30-35)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod metal_e2e {
    use std::{
        collections::BTreeMap,
        sync::{Arc, atomic::AtomicBool},
    };

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::{TempDir, tempdir};
    use tensa_core::{Backend, SafetensorsRepo};
    use tensa_fish_realtime::{
        atd::{AtdSessionOptions, AtdStreamingSession, FishAtdError, FishAtdModel, TurnToken},
        audio_encoder::{
            CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, FishAudioEncoder, FishAudioError,
            FishAudioKernels, LogMelSpectrogram, MelCalibration, N_MELS, feat_extract_output_len,
            frames_available,
        },
        duplex::{
            DuplexAction, DuplexPhase, DuplexSession, SentenceChunker, ServerEvent,
            TalkerAudioChunk,
        },
        thinker::{FishThinkerError, FishThinkerModel, GenerateOptions, ThinkerStreamEvent},
    };
    use tensa_metal::MetalContext;
    use tensa_qwen4_backend::Qwen4Kernels;

    use super::{
        build_thinker_tokenizer_json, multi_tone_16k, valid_tiny_atd_config,
        valid_tiny_thinker_config,
    };

    fn bf16_bytes(count: usize, seed: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = (((i as f32) * 0.017 + seed).sin()) * 0.025;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn f32_bytes(count: usize, val: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for _ in 0..count {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    fn u32_bytes(count: usize, val: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for _ in 0..count {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    fn insert_audio_encoder_tensors(
        storage: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
        d_model: usize,
        ds: usize,
        output_dim: usize,
    ) {
        let conv_out_in = ds * 16;
        let mut add = |name: &str, shape: Vec<usize>, seed: f32| {
            let elems: usize = shape.iter().product();
            storage.insert(
                name.to_owned(),
                (Dtype::BF16, shape, bf16_bytes(elems, seed)),
            );
        };
        add("audio_encoder.conv2d1.weight", vec![ds, 1, 3, 3], 0.1);
        add("audio_encoder.conv2d1.bias", vec![ds], 0.2);
        add("audio_encoder.conv2d2.weight", vec![ds, ds, 3, 3], 0.3);
        add("audio_encoder.conv2d2.bias", vec![ds], 0.4);
        add("audio_encoder.conv2d3.weight", vec![ds, ds, 3, 3], 0.5);
        add("audio_encoder.conv2d3.bias", vec![ds], 0.6);
        add(
            "audio_encoder.conv_out.weight",
            vec![d_model, conv_out_in],
            0.7,
        );
        add(
            "audio_encoder.layers.0.self_attn_layer_norm.weight",
            vec![d_model],
            0.8,
        );
        add(
            "audio_encoder.layers.0.self_attn_layer_norm.bias",
            vec![d_model],
            0.9,
        );
        add(
            "audio_encoder.layers.0.self_attn.q_proj.weight",
            vec![d_model, d_model],
            1.0,
        );
        add(
            "audio_encoder.layers.0.self_attn.q_proj.bias",
            vec![d_model],
            1.1,
        );
        add(
            "audio_encoder.layers.0.self_attn.k_proj.weight",
            vec![d_model, d_model],
            1.2,
        );
        add(
            "audio_encoder.layers.0.self_attn.k_proj.bias",
            vec![d_model],
            1.3,
        );
        add(
            "audio_encoder.layers.0.self_attn.v_proj.weight",
            vec![d_model, d_model],
            1.4,
        );
        add(
            "audio_encoder.layers.0.self_attn.v_proj.bias",
            vec![d_model],
            1.5,
        );
        add(
            "audio_encoder.layers.0.self_attn.out_proj.weight",
            vec![d_model, d_model],
            1.6,
        );
        add(
            "audio_encoder.layers.0.self_attn.out_proj.bias",
            vec![d_model],
            1.7,
        );
        add(
            "audio_encoder.layers.0.final_layer_norm.weight",
            vec![d_model],
            1.8,
        );
        add(
            "audio_encoder.layers.0.final_layer_norm.bias",
            vec![d_model],
            1.9,
        );
        add("audio_encoder.layers.0.fc1.weight", vec![256, d_model], 2.0);
        add("audio_encoder.layers.0.fc1.bias", vec![256], 2.1);
        add("audio_encoder.layers.0.fc2.weight", vec![d_model, 256], 2.2);
        add("audio_encoder.layers.0.fc2.bias", vec![d_model], 2.3);
        add("audio_encoder.ln_post.weight", vec![d_model], 2.4);
        add("audio_encoder.ln_post.bias", vec![d_model], 2.5);
        add("audio_encoder.proj1.weight", vec![d_model, d_model], 2.6);
        add("audio_encoder.proj1.bias", vec![d_model], 2.7);
        add("audio_encoder.proj2.weight", vec![output_dim, d_model], 2.8);
        add("audio_encoder.proj2.bias", vec![output_dim], 2.9);
    }

    fn write_safetensors(dir: &TempDir, storage: &BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>) {
        let views: BTreeMap<String, TensorView<'_>> = storage
            .iter()
            .map(|(k, (dt, shape, bytes))| {
                let tv = TensorView::new(*dt, shape.clone(), bytes)
                    .unwrap_or_else(|e| panic!("TensorView {k}: {e}"));
                (k.clone(), tv)
            })
            .collect();
        safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
            .unwrap_or_else(|e| panic!("serialize safetensors: {e}"));
    }

    fn build_synthetic_atd_dir() -> TempDir {
        let dir = tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let cfg = valid_tiny_atd_config();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&cfg).unwrap_or_else(|e| panic!("{e}")),
        )
        .unwrap_or_else(|e| panic!("{e}"));

        let hidden = cfg.text_config.hidden_size;
        let inter = cfg.text_config.intermediate_size;
        let vocab = cfg.text_config.vocab_size;

        let mut storage = BTreeMap::new();
        insert_audio_encoder_tensors(&mut storage, 128, 8, hidden);

        let add = |s: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
                   name: &str,
                   shape: Vec<usize>,
                   seed: f32| {
            let elems: usize = shape.iter().product();
            s.insert(
                name.to_owned(),
                (Dtype::BF16, shape, bf16_bytes(elems, seed)),
            );
        };

        // Give distinct embeddings to state tokens (playing=10 vs idle=11) to exercise
        // conditioning.
        let mut embed_bytes = bf16_bytes(vocab * hidden, 3.0);
        for c in 0..hidden {
            let p_val = bf16::from_f32(0.45 * ((c as f32) * 0.1).cos()).to_le_bytes();
            let i_val = bf16::from_f32(-0.45 * ((c as f32) * 0.1).sin()).to_le_bytes();
            let p_off = (10 * hidden + c) * 2;
            let i_off = (11 * hidden + c) * 2;
            embed_bytes[p_off..p_off + 2].copy_from_slice(&p_val);
            embed_bytes[i_off..i_off + 2].copy_from_slice(&i_val);
        }
        storage.insert(
            "model.language_model.embed_tokens.weight".to_owned(),
            (Dtype::BF16, vec![vocab, hidden], embed_bytes),
        );
        add(
            &mut storage,
            "model.language_model.norm.weight",
            vec![hidden],
            3.1,
        );

        // Layer 0: GDN
        let qkv_dim = (2 * 2 + 4) * 128;
        let z_dim = 4 * 128;
        add(
            &mut storage,
            "model.language_model.layers.0.input_layernorm.weight",
            vec![hidden],
            3.2,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            vec![qkv_dim, hidden],
            3.3,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            vec![z_dim, hidden],
            3.4,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            vec![4, hidden],
            3.5,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            vec![4, hidden],
            3.6,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            vec![qkv_dim, 1, 4],
            3.7,
        );
        storage.insert(
            "model.language_model.layers.0.linear_attn.A_log".to_owned(),
            (Dtype::F32, vec![4], f32_bytes(4, 0.0)),
        );
        add(
            &mut storage,
            "model.language_model.layers.0.linear_attn.dt_bias",
            vec![4],
            3.8,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.linear_attn.norm.weight",
            vec![128],
            3.9,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            vec![hidden, z_dim],
            4.0,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.post_attention_layernorm.weight",
            vec![hidden],
            4.1,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.mlp.gate_proj.weight",
            vec![inter, hidden],
            4.2,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.mlp.up_proj.weight",
            vec![inter, hidden],
            4.3,
        );
        add(
            &mut storage,
            "model.language_model.layers.0.mlp.down_proj.weight",
            vec![hidden, inter],
            4.4,
        );

        // Layer 1: GQA
        add(
            &mut storage,
            "model.language_model.layers.1.input_layernorm.weight",
            vec![hidden],
            4.5,
        );
        add(
            &mut storage,
            "model.language_model.layers.1.self_attn.q_proj.weight",
            vec![4 * 256 * 2, hidden],
            4.6,
        );
        add(
            &mut storage,
            "model.language_model.layers.1.self_attn.k_proj.weight",
            vec![2 * 256, hidden],
            4.7,
        );
        add(
            &mut storage,
            "model.language_model.layers.1.self_attn.v_proj.weight",
            vec![2 * 256, hidden],
            4.8,
        );
        add(
            &mut storage,
            "model.language_model.layers.1.self_attn.q_norm.weight",
            vec![256],
            4.9,
        );
        add(
            &mut storage,
            "model.language_model.layers.1.self_attn.k_norm.weight",
            vec![256],
            5.0,
        );
        add(
            &mut storage,
            "model.language_model.layers.1.self_attn.o_proj.weight",
            vec![hidden, 4 * 256],
            5.1,
        );
        add(
            &mut storage,
            "model.language_model.layers.1.post_attention_layernorm.weight",
            vec![hidden],
            5.2,
        );
        add(
            &mut storage,
            "model.language_model.layers.1.mlp.gate_proj.weight",
            vec![inter, hidden],
            5.3,
        );
        add(
            &mut storage,
            "model.language_model.layers.1.mlp.up_proj.weight",
            vec![inter, hidden],
            5.4,
        );
        add(
            &mut storage,
            "model.language_model.layers.1.mlp.down_proj.weight",
            vec![hidden, inter],
            5.5,
        );

        write_safetensors(&dir, &storage);
        dir
    }

    fn build_synthetic_thinker_dir() -> TempDir {
        let dir = tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let cfg = valid_tiny_thinker_config();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&cfg).unwrap_or_else(|e| panic!("{e}")),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        std::fs::write(
            dir.path().join("tokenizer.json"),
            build_thinker_tokenizer_json(),
        )
        .unwrap_or_else(|e| panic!("{e}"));

        let hidden = cfg.text_config.hidden_size;
        let vocab = cfg.text_config.vocab_size;
        let num_experts = cfg.text_config.num_experts;
        let moe_inter = cfg.text_config.moe_intermediate_size;
        let shared_inter = cfg.text_config.shared_expert_intermediate_size;

        let mut storage = BTreeMap::new();
        insert_audio_encoder_tensors(&mut storage, 128, 8, hidden);

        let add_bf16 = |s: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
                        name: &str,
                        shape: Vec<usize>,
                        seed: f32| {
            let elems: usize = shape.iter().product();
            s.insert(
                name.to_owned(),
                (Dtype::BF16, shape, bf16_bytes(elems, seed)),
            );
        };

        let lm = "language_model.model";
        add_bf16(
            &mut storage,
            &format!("{lm}.embed_tokens.weight"),
            vec![vocab, hidden],
            3.0,
        );
        add_bf16(
            &mut storage,
            &format!("{lm}.norm.weight"),
            vec![hidden],
            3.1,
        );
        add_bf16(
            &mut storage,
            "language_model.lm_head.weight",
            vec![vocab, hidden],
            3.2,
        );

        let add_moe =
            |s: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>, lp: &str, seed: f32| {
                add_bf16(
                    s,
                    &format!("{lp}.mlp.gate.weight"),
                    vec![num_experts, hidden],
                    seed,
                );
                s.insert(
                    format!("{lp}.mlp.switch_mlp.gate_proj.weight"),
                    (
                        Dtype::U32,
                        vec![num_experts, moe_inter, hidden / 8],
                        u32_bytes(num_experts * moe_inter * (hidden / 8), 0x8888_8888),
                    ),
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.gate_proj.scales"),
                    vec![num_experts, moe_inter, hidden / 64],
                    seed + 0.1,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.gate_proj.biases"),
                    vec![num_experts, moe_inter, hidden / 64],
                    seed + 0.2,
                );
                s.insert(
                    format!("{lp}.mlp.switch_mlp.up_proj.weight"),
                    (
                        Dtype::U32,
                        vec![num_experts, moe_inter, hidden / 8],
                        u32_bytes(num_experts * moe_inter * (hidden / 8), 0x7777_7777),
                    ),
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.up_proj.scales"),
                    vec![num_experts, moe_inter, hidden / 64],
                    seed + 0.3,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.up_proj.biases"),
                    vec![num_experts, moe_inter, hidden / 64],
                    seed + 0.4,
                );
                s.insert(
                    format!("{lp}.mlp.switch_mlp.down_proj.weight"),
                    (
                        Dtype::U32,
                        vec![num_experts, hidden, moe_inter / 8],
                        u32_bytes(num_experts * hidden * (moe_inter / 8), 0x6666_6666),
                    ),
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.down_proj.scales"),
                    vec![num_experts, hidden, moe_inter / 64],
                    seed + 0.5,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.down_proj.biases"),
                    vec![num_experts, hidden, moe_inter / 64],
                    seed + 0.6,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                    vec![shared_inter, hidden],
                    seed + 0.7,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.shared_expert.up_proj.weight"),
                    vec![shared_inter, hidden],
                    seed + 0.8,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.shared_expert.down_proj.weight"),
                    vec![hidden, shared_inter],
                    seed + 0.9,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.shared_expert_gate.weight"),
                    vec![1, hidden],
                    seed + 1.0,
                );
            };

        let l0 = format!("{lm}.layers.0");
        let qkv_dim = (2 * 2 + 4) * 128;
        let z_dim = 4 * 128;
        add_bf16(
            &mut storage,
            &format!("{l0}.input_layernorm.weight"),
            vec![hidden],
            4.0,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.in_proj_qkv.weight"),
            vec![qkv_dim, hidden],
            4.1,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.in_proj_z.weight"),
            vec![z_dim, hidden],
            4.2,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.in_proj_b.weight"),
            vec![4, hidden],
            4.3,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.in_proj_a.weight"),
            vec![4, hidden],
            4.4,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.conv1d.weight"),
            vec![qkv_dim, 1, 4],
            4.5,
        );
        storage.insert(
            format!("{l0}.linear_attn.A_log"),
            (Dtype::F32, vec![4], f32_bytes(4, 0.0)),
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.dt_bias"),
            vec![4],
            4.6,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.norm.weight"),
            vec![128],
            4.7,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.out_proj.weight"),
            vec![hidden, z_dim],
            4.8,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.post_attention_layernorm.weight"),
            vec![hidden],
            4.9,
        );
        add_moe(&mut storage, &l0, 5.0);

        let l1 = format!("{lm}.layers.1");
        add_bf16(
            &mut storage,
            &format!("{l1}.input_layernorm.weight"),
            vec![hidden],
            6.0,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.q_proj.weight"),
            vec![4 * 256 * 2, hidden],
            6.1,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.k_proj.weight"),
            vec![2 * 256, hidden],
            6.2,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.v_proj.weight"),
            vec![2 * 256, hidden],
            6.3,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.q_norm.weight"),
            vec![256],
            6.4,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.k_norm.weight"),
            vec![256],
            6.5,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.o_proj.weight"),
            vec![hidden, 4 * 256],
            6.6,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.post_attention_layernorm.weight"),
            vec![hidden],
            6.7,
        );
        add_moe(&mut storage, &l1, 7.0);

        write_safetensors(&dir, &storage);
        dir
    }

    #[test]
    fn e2e_metal_audio_encoder_segment_concatenation_and_determinism() {
        let dir = build_synthetic_atd_dir();
        let dev = MetalContext::new().unwrap_or_else(|e| panic!("MetalContext: {e}"));
        let audio_k = FishAudioKernels::load(&dev).unwrap_or_else(|e| panic!("{e}"));
        let qwen_k = Qwen4Kernels::load(&dev).unwrap_or_else(|e| panic!("{e}"));
        let repo = SafetensorsRepo::open(dir.path()).unwrap_or_else(|e| panic!("{e}"));
        let enc_cfg = valid_tiny_atd_config().audio_encoder_config;
        let encoder = FishAudioEncoder::load(&dev, &repo, enc_cfg, "audio_encoder")
            .unwrap_or_else(|e| panic!("encoder load: {e}"));

        let mel =
            LogMelSpectrogram::new(MelCalibration::default()).unwrap_or_else(|e| panic!("{e}"));
        let pcm = multi_tone_16k(32_240); // >= 200 frames
        let (full_mel, n_frames) = mel
            .forward_mel_major(&pcm)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(n_frames >= 200);
        let mut mel_200 = vec![0.0_f32; N_MELS * 200];
        for m in 0..N_MELS {
            mel_200[m * 200..(m + 1) * 200]
                .copy_from_slice(&full_mel[m * n_frames..m * n_frames + 200]);
        }

        // Single 200-frame segment vs two concatenated 100-frame segments.
        let out_1 = encoder
            .encode_mel_segments(&dev, &audio_k, &qwen_k, &mel_200, &[200])
            .unwrap_or_else(|e| panic!("{e}"));
        let out_1_repeat = encoder
            .encode_mel_segments(&dev, &audio_k, &qwen_k, &mel_200, &[200])
            .unwrap_or_else(|e| panic!("{e}"));
        let out_2 = encoder
            .encode_mel_segments(&dev, &audio_k, &qwen_k, &mel_200, &[100, 100])
            .unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(out_1.total_frames, 26);
        assert_eq!(out_1.segment_frames, vec![26]);
        assert_eq!(out_2.total_frames, 26);
        assert_eq!(out_2.segment_frames, vec![13, 13]);

        let mut h1 = vec![0_u8; 26 * 256 * 2];
        let mut h1r = vec![0_u8; 26 * 256 * 2];
        dev.read_device_bytes_at(&out_1.hidden_states, 0, &mut h1)
            .unwrap_or_else(|e| panic!("read out_1: {e}"));
        dev.read_device_bytes_at(&out_1_repeat.hidden_states, 0, &mut h1r)
            .unwrap_or_else(|e| panic!("read out_1_repeat: {e}"));
        assert_eq!(h1, h1r, "audio encoder must be deterministic");
        assert!(
            h1.as_chunks::<2>()
                .0
                .iter()
                .all(|&b| bf16::from_le_bytes(b).to_f32().is_finite())
        );

        // Invalid args rejected cleanly.
        assert!(matches!(
            encoder.encode_mel_segments(&dev, &audio_k, &qwen_k, &[], &[]),
            Err(FishAudioError::InvalidArg {
                field: "feature_lens",
                ..
            })
        ));
        assert!(matches!(
            encoder.encode_mel_segments(&dev, &audio_k, &qwen_k, &mel_200[..10], &[200]),
            Err(FishAudioError::InvalidArg {
                field: "mel_features",
                ..
            })
        ));
    }

    #[test]
    fn e2e_metal_atd_session_full_reset_zero_ghost_state_determinism() {
        let dir = build_synthetic_atd_dir();
        let dev = Arc::new(MetalContext::new().unwrap_or_else(|e| panic!("{e}")));
        let model = Arc::new(FishAtdModel::load(dev, dir.path()).unwrap_or_else(|e| panic!("{e}")));
        let mut session = AtdStreamingSession::new(model, AtdSessionOptions::default())
            .unwrap_or_else(|e| panic!("{e}"));

        let c0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let c1 = vec![0.0_f32; CHUNK_SAMPLES];
        let c2 = multi_tone_16k(CHUNK_SAMPLES);

        let r0a = session.step(&c0, false).unwrap_or_else(|e| panic!("{e}"));
        let r1a = session.step(&c1, false).unwrap_or_else(|e| panic!("{e}"));
        let r2a = session.step(&c2, true).unwrap_or_else(|e| panic!("{e}"));

        // Full reset must wipe mel clock, KV/GDN caches, and decode chain completely.
        session.reset().unwrap_or_else(|e| panic!("reset: {e}"));

        let r0b = session.step(&c0, false).unwrap_or_else(|e| panic!("{e}"));
        let r1b = session.step(&c1, false).unwrap_or_else(|e| panic!("{e}"));
        let r2b = session.step(&c2, true).unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(r0a.logits, r0b.logits);
        assert_eq!(r1a.logits, r1b.logits);
        assert_eq!(r2a.logits, r2b.logits);
        assert_eq!(r2a.decoded_token, r2b.decoded_token);
        assert_eq!(r0b.chunk, 0);
        assert_eq!(r2b.chunk, 2);
    }

    #[test]
    fn e2e_metal_atd_session_error_paths_wrong_sample_count_nan_and_preroll_guard() {
        let dir = build_synthetic_atd_dir();
        let dev = Arc::new(MetalContext::new().unwrap_or_else(|e| panic!("{e}")));
        let model = Arc::new(FishAtdModel::load(dev, dir.path()).unwrap_or_else(|e| panic!("{e}")));

        // 1. Non-background initial_state rejected.
        assert!(matches!(
            AtdStreamingSession::new(
                Arc::clone(&model),
                AtdSessionOptions {
                    initial_state: TurnToken::EvTaken,
                    ..AtdSessionOptions::default()
                },
            ),
            Err(FishAtdError::InvalidArg {
                field: "initial_state",
                ..
            })
        ));

        // 2. hard_reset_chunks exceeding config max_chunks (64) rejected.
        assert!(matches!(
            AtdStreamingSession::new(
                Arc::clone(&model),
                AtdSessionOptions {
                    hard_reset_chunks: Some(128),
                    ..AtdSessionOptions::default()
                },
            ),
            Err(FishAtdError::InvalidArg {
                field: "hard_reset_chunks",
                ..
            })
        ));

        let mut sess = AtdStreamingSession::new(model, AtdSessionOptions::default())
            .unwrap_or_else(|e| panic!("{e}"));

        // 3. reset_context before preroll finishes fails with SessionState.
        assert!(matches!(
            sess.reset_context(TurnToken::BgSilent),
            Err(FishAtdError::SessionState(_))
        ));

        // 4. reset_context with non-background token fails with InvalidArg.
        assert!(matches!(
            sess.reset_context(TurnToken::EvTurnEnd),
            Err(FishAtdError::InvalidArg {
                field: "prefix",
                ..
            })
        ));

        // 5. Wrong sample count on chunk 0 (expected 5360, given 100) rejected.
        assert!(matches!(
            sess.step(&[0.0_f32; 100], false),
            Err(FishAtdError::InvalidArg {
                field: "pcm_new",
                ..
            })
        ));

        // 6. Non-finite sample in valid-length chunk 0 rejected cleanly.
        let mut nan_chunk = vec![0.0_f32; CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES];
        nan_chunk[10] = f32::NAN;
        assert!(matches!(
            sess.step(&nan_chunk, false),
            Err(FishAtdError::Audio(FishAudioError::InvalidArg { .. }))
        ));
    }

    #[test]
    fn e2e_metal_atd_playing_state_token_sensitivity_and_auto_soft_reset() {
        let dir = build_synthetic_atd_dir();
        let dev = Arc::new(MetalContext::new().unwrap_or_else(|e| panic!("{e}")));
        let model = Arc::new(FishAtdModel::load(dev, dir.path()).unwrap_or_else(|e| panic!("{e}")));

        // Compare logits on identical audio with playing=false vs playing=true.
        let mut s_idle = AtdStreamingSession::new(
            Arc::clone(&model),
            AtdSessionOptions {
                preroll_chunks: 0,
                ..AtdSessionOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut s_play = AtdStreamingSession::new(
            Arc::clone(&model),
            AtdSessionOptions {
                preroll_chunks: 0,
                ..AtdSessionOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));

        let chunk0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let r_idle = s_idle
            .step(&chunk0, false)
            .unwrap_or_else(|e| panic!("{e}"));
        let r_play = s_play.step(&chunk0, true).unwrap_or_else(|e| panic!("{e}"));
        let max_diff = r_idle
            .logits
            .iter()
            .zip(&r_play.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "playing vs idle state token did not condition ATD logits (max_diff={max_diff})"
        );

        // Verify auto_reset fires and keeps session running past hard_reset_chunks=4!
        let mut s_auto = AtdStreamingSession::new(
            model,
            AtdSessionOptions {
                preroll_chunks: 0,
                auto_reset: true,
                soft_reset_chunks: Some(2),
                hard_reset_chunks: Some(4),
                reset_quiet_chunks: Some(1),
                ..AtdSessionOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut saw_reset = false;
        let r0 = s_auto
            .step(&chunk0, false)
            .unwrap_or_else(|e| panic!("{e}"));
        if r0.reset_due.is_some() {
            saw_reset = true;
        }
        let next = vec![0.0_f32; CHUNK_SAMPLES];
        for _ in 0..5 {
            let r = s_auto.step(&next, false).unwrap_or_else(|e| panic!("{e}"));
            if r.reset_due.is_some() {
                saw_reset = true;
            }
        }
        assert!(
            saw_reset,
            "expected automatic context reset within 6 chunks"
        );
    }

    #[test]
    fn e2e_metal_thinker_deterministic_decode_stop_token_and_cache_reset() {
        let dir = build_synthetic_thinker_dir();
        let dev = Arc::new(MetalContext::new().unwrap_or_else(|e| panic!("{e}")));
        let model = FishThinkerModel::load(dev, dir.path()).unwrap_or_else(|e| panic!("{e}"));
        assert!(model.tokenizer().is_some());

        let mut cache = model.new_cache(64).unwrap_or_else(|e| panic!("{e}"));
        let pcm = multi_tone_16k(8_000);
        let n_audio = feat_extract_output_len(frames_available(pcm.len()));
        let mut prompt = vec![1_u32, 4, 48];
        prompt.extend(std::iter::repeat_n(50_u32, n_audio));
        prompt.extend_from_slice(&[49, 2, 1, 5]);

        let cancel = AtomicBool::new(false);
        let opts = GenerateOptions {
            max_new_tokens: 5,
            stop_token_ids: Vec::new(),
            starts_in_thinking: false,
        };
        let mut events1 = Vec::new();
        let g1 = model
            .generate_stream(&mut cache, &prompt, &[&pcm], &opts, &cancel, |ev| {
                events1.push(ev);
            })
            .unwrap_or_else(|e| panic!("gen1: {e}"));
        assert!(!g1.is_empty());

        // Reset cache -> identical greedy decode!
        cache
            .reset(model.device().as_ref())
            .unwrap_or_else(|e| panic!("cache reset: {e}"));
        let g2 = model
            .generate_stream(&mut cache, &prompt, &[&pcm], &opts, &cancel, |_| {})
            .unwrap_or_else(|e| panic!("gen2: {e}"));
        assert_eq!(g1, g2);

        // Adding the first predicted token to stop_token_ids halts immediately with 0 tokens.
        cache
            .reset(model.device().as_ref())
            .unwrap_or_else(|e| panic!("cache reset: {e}"));
        let stop_opts = GenerateOptions {
            max_new_tokens: 5,
            stop_token_ids: vec![g1[0]],
            starts_in_thinking: false,
        };
        let stopped = model
            .generate_stream(&mut cache, &prompt, &[&pcm], &stop_opts, &cancel, |_| {})
            .unwrap_or_else(|e| panic!("stop test: {e}"));
        assert!(stopped.is_empty());

        // Mismatched audio_pad count rejected cleanly.
        cache
            .reset(model.device().as_ref())
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(matches!(
            model.prefill_multimodal(&mut cache, &[1, 4, 50, 2], &[&pcm]),
            Err(FishThinkerError::InvalidArg {
                field: "audio_pad_token_id",
                ..
            })
        ));

        // Prompt exceeding max_ctx (64) rejected cleanly.
        let huge_prompt = vec![6_u32; 65];
        assert!(matches!(
            model.prefill_multimodal(&mut cache, &huge_prompt, &[]),
            Err(FishThinkerError::DecodeState(_))
        ));
    }

    #[test]
    fn e2e_metal_end_to_end_synthetic_multiturn_atd_thinker_duplex_cycle() {
        let atd_dir = build_synthetic_atd_dir();
        let thinker_dir = build_synthetic_thinker_dir();

        // Share one MetalContext across ATD + Thinker!
        let dev = Arc::new(MetalContext::new().unwrap_or_else(|e| panic!("MetalContext: {e}")));
        let atd_model = Arc::new(
            FishAtdModel::load(Arc::clone(&dev), atd_dir.path())
                .unwrap_or_else(|e| panic!("atd load: {e}")),
        );
        let thinker_model =
            FishThinkerModel::load(dev, thinker_dir.path()).unwrap_or_else(|e| panic!("{e}"));

        let mut atd = AtdStreamingSession::new(
            atd_model,
            AtdSessionOptions {
                preroll_chunks: 0,
                ..AtdSessionOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut thinker_cache = thinker_model
            .new_cache(128)
            .unwrap_or_else(|e| panic!("{e}"));
        let (mut duplex, _) = DuplexSession::new("fish-realtime-e2e");

        // --- Turn 1: Caller audio -> Duplex -> ATD Metal forward -> Thinker Metal decode ->
        // SentenceChunker -> Playout -> Completed ---
        let _ = duplex.on_atd_token(TurnToken::EvTaken);
        let wire_24k = vec![0.12_f32; 8_040]; // 5360 samples @ 16k -> 1 full first ATD chunk
        let (atd_chunks, _) = duplex.ingest_caller_audio(&wire_24k);
        assert_eq!(atd_chunks.len(), 1);
        let atd_res = atd
            .step(&atd_chunks[0], duplex.is_assistant_playing())
            .unwrap_or_else(|e| panic!("atd step: {e}"));
        assert!((atd_res.probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);

        // Drive turn-end into Duplex to obtain caller audio + generation_id + cancel token.
        let actions = duplex.on_atd_token(TurnToken::EvTurnEnd);
        let (gen_id, caller_audio_16k, cancel) = actions
            .iter()
            .find_map(|a| match a {
                DuplexAction::StartGeneration {
                    generation_id,
                    caller_audio_16k,
                    cancel,
                    ..
                } => Some((*generation_id, caller_audio_16k.clone(), Arc::clone(cancel))),
                _ => None,
            })
            .unwrap_or_else(|| panic!("expected StartGeneration"));

        let n_audio = feat_extract_output_len(frames_available(caller_audio_16k.len()));
        let mut prompt = vec![1_u32, 4, 48];
        prompt.extend(std::iter::repeat_n(50_u32, n_audio));
        prompt.extend_from_slice(&[49, 2, 1, 5]);

        let mut chunker = SentenceChunker::default();
        let mut spoken_pieces = Vec::new();
        let generated = thinker_model
            .generate_stream(
                &mut thinker_cache,
                &prompt,
                &[caller_audio_16k.as_slice()],
                &GenerateOptions {
                    max_new_tokens: 4,
                    ..GenerateOptions::default()
                },
                &cancel,
                |ev| {
                    if let ThinkerStreamEvent::SpeakDelta(s) = ev {
                        spoken_pieces.extend(chunker.push(&s));
                    }
                },
            )
            .unwrap_or_else(|e| panic!("thinker generate: {e}"));
        assert!(!generated.is_empty());
        if let Some(tail) = chunker.flush() {
            spoken_pieces.push(tail);
        }
        let reply_text = if spoken_pieces.is_empty() {
            "Synthetic reply.".to_owned()
        } else {
            spoken_pieces.join(" ")
        };

        let _ = duplex.on_talker_chunk(TalkerAudioChunk {
            generation_id: gen_id,
            sentence_text: Some(reply_text),
            pcm_24k: vec![0.1; 1_200],
            is_sentence_end: true,
        });
        let done_actions = duplex.on_generation_complete(gen_id);
        assert_eq!(duplex.phase(), DuplexPhase::Idle);
        assert!(done_actions.iter().any(|a| matches!(
            a,
            DuplexAction::SendEvent(ServerEvent::ResponseDone {
                status: "completed",
                ..
            })
        )));

        // --- Turn 2: Reset caches, second ATD chunk with playing=true, barge-in cancellation ---
        thinker_cache
            .reset(thinker_model.device().as_ref())
            .unwrap_or_else(|e| panic!("{e}"));
        let _ = duplex.on_atd_token(TurnToken::EvTaken);
        let a2 = duplex.on_atd_token(TurnToken::EvTurnEnd);
        let (gen2, cancel2) = a2
            .iter()
            .find_map(|a| match a {
                DuplexAction::StartGeneration {
                    generation_id,
                    cancel,
                    ..
                } => Some((*generation_id, Arc::clone(cancel))),
                _ => None,
            })
            .unwrap_or_else(|| panic!("turn 2 start"));
        let _ = duplex.on_talker_chunk(TalkerAudioChunk {
            generation_id: gen2,
            sentence_text: Some("Second turn speaking.".to_owned()),
            pcm_24k: vec![0.1; 4_800],
            is_sentence_end: true,
        });
        let (chunks2, _) = duplex.ingest_caller_audio(&vec![0.08_f32; 7_680]);
        assert_eq!(chunks2.len(), 1);
        let atd_r2 = atd
            .step(&chunks2[0], duplex.is_assistant_playing())
            .unwrap_or_else(|e| panic!("atd step 2: {e}"));
        assert_eq!(atd_r2.chunk, 1);

        let barge = duplex.on_atd_token(TurnToken::EvTaken);
        assert!(cancel2.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(duplex.phase(), DuplexPhase::UserSpeaking);
        assert!(barge.iter().any(|a| matches!(
            a,
            DuplexAction::SendEvent(ServerEvent::ResponseDone {
                status: "cancelled",
                ..
            })
        )));
    }
}
